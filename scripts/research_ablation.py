"""Execute the four predeclared P4 fits; keep the new Confirm closed.

The P2/P3 CLI deliberately rejects other stages. This driver adds only the
agreed A1/A2/A3 recipes and reuses its trainer, scorer and resource monitor.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
# Preserve the verified native DLL load order on this Windows environment.
import lightgbm
import torch
import numpy as np

from alpha_connectome.research import (EVIDENCE, bootstrap_scores, evaluate, file_hash, paired_comparison,
                                       utc_now, versions, write_json)
from alpha_connectome.research_continuation import (
    P4, SPLIT, ContinuationStore, RecipeStore, checked_file, prepare_data, read,
    split_manifest, validate_code_lock, validate_compare_gate,
)
from alpha_connectome.research_neural import configure_runtime, state_sha256, train_neural
from alpha_connectome.research_blend import _Bases, _OrderedBlendStore
from research_followup import (OwnWorkerWatch, WATCHDOG_POLICY, execution_snapshot,
                               require_headroom)

RECIPES = {
    "P4-A1-SEPARATE-S17": {"family": "targets", "loss": "weighted_mse"},
    "P4-A2-W256-S17": {"family": "memory", "window": 256, "loss": "weighted_mse"},
    "P4-A2-W1024-S17": {"family": "memory", "window": 1024, "loss": "weighted_mse"},
    "P4-A3-MSE-S17": {"family": "gru", "loss": "mse"},
}
LIMITS = {"minimum_available_ram_gib": 8, "minimum_commit_headroom_gib": 8,
          "minimum_free_disk_gib": 16, "minimum_free_gpu_gib": 4,
          "cpu_threads_per_fit": 4, "maximum_concurrent_gpu_fits": 2}


def module_and_model(key):
    entry = RECIPES[key]
    module = importlib.import_module("alpha_connectome.research_" + entry["family"])
    kwargs = {"seed": 17}
    if "window" in entry:
        kwargs["window"] = entry["window"]
    return module, module.build_model(**kwargs)


def historical_controls():
    """Authenticate artifacts against their own historical source snapshots."""
    parent = EVIDENCE / "P2"
    recipes = read(parent / "seed17/recipes.json")
    from alpha_connectome.research_stages import validate_gate
    validate_gate(parent, "compare")
    old_gate = read(parent / "compare_open.json")
    old_plan = read(parent / "evaluation_plan.json")
    old_summary = read(parent / "catalogue_summary.json")
    if old_summary["evaluation_plan_sha256"] != file_hash(parent / "evaluation_plan.json"):
        raise ValueError("historical summary has a different evaluation plan")
    split = split_manifest()
    old_split = read(parent / "split.json")
    for role in ("fit", "tune", "compare"):
        if old_split["memberships"][role] != split["memberships"][role]:
            raise ValueError("historical control membership/order mismatch")
    paths = [parent / name for name in ("seed17/recipes.json", "protocol.json", "split.json", "ready.json",
                                        "scaler_X0.npz", "scaler_X1.npz", "weight_mean.npy",
                                        "compare_source_arrays.json", "cache_verification.json",
                                        "compare_open.json", "evaluation_plan.json", "catalogue_summary.json")]
    result = {"models": {}, "scientific_control": "unchanged P2 weighted GRU and same P2 LGB; no refit"}
    for key in ("P2-GRU-S17", "P2-LGB"):
        selection_path = parent / "selections" / f"{key}.json"
        selection = read(selection_path)
        paths.append(selection_path)
        historical = old_summary["results"][key]
        if (file_hash(selection_path) != old_gate["selection_sha256"][key]
                or file_hash(selection_path) != historical["selection_sha256"]):
            raise ValueError("control selection differs from historical gate/summary")
        attempt = EVIDENCE / selection["attempt_dir"]
        paths.append(checked_file((attempt / "binding.json").relative_to(ROOT), selection["fit_binding_sha256"]))
        binding = read(attempt / "binding.json")
        if (binding["fit_seq_ix"] != split["memberships"]["fit"]
                or binding["tune_seq_ix"] != split["memberships"]["tune"]):
            raise ValueError("historical fit binding has different memberships")
        if key == "P2-GRU-S17":
            prefit_path = attempt / "fit/prefit.json"
            prefit = read(prefit_path)
            paths.extend([prefit_path,
                checked_file("seed17/recipes.json", prefit["protocol_sha256"], parent),
                checked_file("split.json", prefit["split_manifest_sha256"], parent)])
            for name, digest in prefit["coordinator_provenance"]["file_sha256"].items():
                paths.append(checked_file(name, digest, parent / "seed17"))
            if (prefit["fit_ids"] != split["memberships"]["fit"]
                    or prefit["tune_ids"] != split["memberships"]["tune"]):
                raise ValueError("historical neural prefit changed membership")
            for name in ("scaler_X0.npz", "weight_mean.npy"):
                if file_hash(parent / name) != file_hash(parent / "seed17" / name):
                    raise ValueError("shared preprocessing differs from historical GRU")
        for name, digest in selection["artifacts"].items():
            paths.append(checked_file(name, digest, EVIDENCE))
        checkpoint = selection["checkpoint"]
        checked_file(checkpoint["path"], checkpoint["sha256"])
        sources = {}
        for name, digest in recipes["recipes"][key]["code_sha256"].items():
            candidates = [parent / "source_snapshot_v2" / name, parent / "source_snapshot" / name, ROOT / name]
            matches = [p for p in candidates if p.is_file() and file_hash(p) == digest]
            if not matches:
                raise ValueError(f"historical control source unavailable: {name}")
            sources[name] = {"path": matches[0].relative_to(ROOT).as_posix(), "sha256": digest}
            paths.append(matches[0])
        compare = EVIDENCE / selection["attempt_dir"] / "compare"
        if (compare.resolve() != (EVIDENCE / old_plan["report_entries"][key]["evaluation_dir"]).resolve()
                or read(compare / "metrics.json") != historical["compare"]):
            raise ValueError("control evaluation differs from historical plan/summary")
        _Bases([compare, compare], split["memberships"]["compare"], "compare")
        paths.extend(compare / name for name in ("predictions.npy", "moments.npz", "metrics.json"))
        result["models"][key] = {"selection": selection_path.relative_to(ROOT).as_posix(),
                                  "compare": compare.relative_to(ROOT).as_posix(), "sources": sources}
    blend = parent / "compositions/compare/C0-LGB"
    blend_selection = EVIDENCE / old_plan["report_entries"]["C0-LGB"]["selection"]
    paths.append(checked_file(blend_selection.relative_to(EVIDENCE), old_summary["results"]["C0-LGB"]["selection_sha256"], EVIDENCE))
    if (blend.resolve() != (EVIDENCE / old_plan["report_entries"]["C0-LGB"]["evaluation_dir"]).resolve()
            or read(blend / "metrics.json") != old_summary["results"]["C0-LGB"]["compare"]):
        raise ValueError("strong blend differs from historical plan/summary")
    _Bases([blend, blend], split["memberships"]["compare"], "compare")
    paths.extend(blend / name for name in ("predictions.npy", "moments.npz", "metrics.json"))
    result["blend_compare"] = blend.relative_to(ROOT).as_posix()
    result["artifact_sha256"] = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(set(paths))}
    result["created_utc"] = utc_now()
    return result


def freeze():
    """Write all scientific choices before preparation, fit or Compare."""
    if (P4 / "implementation.json").exists():
        raise FileExistsError("P4 implementation is already frozen")
    manifest = split_manifest()
    controls = historical_controls()
    reference = read(EVIDENCE / "P2/seed17/recipes.json")
    from alpha_connectome.research_gru import build_model as build_gru
    if state_sha256(build_gru(17)) != reference["recipes"]["P2-GRU-S17"]["initial_state_sha256"]:
        raise ValueError("GRU control initialization changed")
    code = [ROOT / "scripts" / name for name in
            ("research_ablation.py", "prepare_research_continuation.py", "research_followup.py", "research_wave.py", "build_research_gru.py")]
    code += [ROOT / "src/alpha_connectome" / name for name in
             ("research_continuation.py", "research_neural.py", "research.py", "research_blend.py",
              "research_gru.py", "research_targets.py", "research_memory.py", "research_attention.py",
              "native_gru.cpp", "research_lgb.py", "research_ridge.py", "research_stages.py", "data.py", "features.py", "paths.py", "metric.py")]
    snapshots = P4 / "source_snapshot"
    for path in code:
        destination = snapshots / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    protocol = deepcopy(read(EVIDENCE / "P2/protocol.json"))
    protocol.update(id="research_20261101/P4",
                    memberships=manifest["memberships"], membership_sha256=manifest["membership_sha256"],
                    source_manifest_sha256=file_hash(SPLIT),
                    source_p2_ready_sha256=file_hash(EVIDENCE / "P2/ready.json"),
                    preprocessing_refit=False, cache_X1=False, frozen_utc=utc_now(),
                    stage_preprocessing_code_sha256=file_hash(ROOT / "src/alpha_connectome/research_continuation.py"),
                    authorization="user go; methodology section 9", confirm_open=False)
    protocol.pop("source_recipe_sha256", None)
    write_json(P4 / "protocol.json", protocol, exclusive=True)
    write_json(P4 / "controls.json", controls, exclusive=True)
    recipe_files = []
    for key, entry in RECIPES.items():
        module, model = module_and_model(key)
        config = deepcopy(reference)
        config["protocol"].update(id=key, stage="P4", recipe_order=[key],
                                  split_manifest=SPLIT.relative_to(ROOT).as_posix(),
                                  primary_control="P2-LGB/GRU50/50", run_permission=True,
                                  external_data_permission="authorized datasets; P4 development only")
        config["scaler"]["fit_part"] = "exact immutable P2 Fit512 scaler reused and SHA-verified"
        config["execution_binding"] = {"stage": "P4", "root": P4.relative_to(ROOT).as_posix(),
                                        "resource_guards": LIMITS, "budget": "open"}
        config["loss"]["neural_kind"] = entry["loss"]
        if entry["loss"] == "mse":
            from alpha_connectome.research_neural import MSE_NEURAL_DESCRIPTION
            config["loss"]["neural"] = MSE_NEURAL_DESCRIPTION
        config["recipes"] = {key: {**entry, "seed": 17, "representation": "X0",
            "model_module": type(model).__module__, "model_class": type(model).__qualname__,
            "context_steps": model.context_steps, "model_source_sha256": file_hash(inspect.getfile(type(model))),
            "initial_state_sha256": state_sha256(model), "parameter_count": sum(p.numel() for p in model.parameters())}}
        directory = P4 / "recipes" / key
        recipe_path = directory / "recipe.json"
        write_json(recipe_path, config, exclusive=True)
        recipe_files.append(recipe_path)
        bound = dict(protocol, source_recipe_sha256=file_hash(recipe_path))
        write_json(directory / "protocol.json", bound, exclusive=True)
        recipe_files.append(directory / "protocol.json")
    from alpha_connectome.research_gru import DEFAULT_LIBRARY
    artifacts = [SPLIT, P4 / "protocol.json", P4 / "controls.json", *recipe_files,
                 DEFAULT_LIBRARY, DEFAULT_LIBRARY.with_suffix(".build.json")]
    implementation = {
        "status": "frozen", "run_permission": True, "created_utc": utc_now(),
        "recipe_order": list(RECIPES), "budget": "open", "resource_guards": LIMITS,
        "watchdog": WATCHDOG_POLICY, "versions": versions(), "split_sha256": file_hash(SPLIT),
        "code_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in code},
        "artifact_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in artifacts},
        "selection": "Tune mean Global WP; epochs1/3/6/10, earliest tie; all choices precede Compare",
        "contrasts": {"A1": "separate vs P2 shared weighted GRU", "A3": "MSE vs P2 weighted GRU",
                      "A2": "same attention, window1024 vs256", "pipeline": "fixed LGB/new-model50/50 vs P2 LGB/GRU50/50"},
        "development_promotion": "blend mean_delta > 0, both target deltas >= 0 and lower paired95CI mean_delta > 0; otherwise no automatic expansion",
        "new_confirm": "reserved only; not accessible from this driver",
    }
    write_json(P4 / "implementation.json", implementation, exclusive=True)
    return {"status": "frozen_awaiting_independent_review", "sha256": file_hash(P4 / "implementation.json")}


def require_review():
    lock = validate_code_lock()
    review = read(P4 / "implementation_review.json")
    if (review.get("status") not in ("PASS", "PASS_WITH_RISKS")
            or review.get("implementation_sha256") != file_hash(P4 / "implementation.json")):
        raise PermissionError("independent implementation review is missing or stale")
    if versions() != lock["versions"]:
        raise ValueError("environment changed since freeze")
    return lock


def predictor_for(key, model, evidence):
    family = RECIPES[key]["family"]
    if family == "gru":
        from alpha_connectome.research_gru import NativeGRUPredictor, _check_synthetic_parity
        predictor = NativeGRUPredictor(model)
        try:
            parity = _check_synthetic_parity(model, predictor, steps=20000)
        except BaseException:
            predictor.close()
            raise
    else:
        module = importlib.import_module("alpha_connectome.research_" + family)
        predictor = module.make_predictor(model, device="cuda:0")
        try:
            parity = module.check_synthetic_parity(model, steps=20000)
        except BaseException:
            close = getattr(predictor, "close", None)
            if callable(close):
                close()
            raise
    identity = state_sha256(model)
    parity_path = evidence / f"parity_{identity}.json"
    if not parity_path.exists():
        write_json(parity_path, parity, exclusive=True)
    predictor.provenance["parity_evidence_sha256"] = file_hash(parity_path)
    return predictor


def fit(key, attempt):
    lock = require_review()
    if (P4 / "compare_open.json").exists():
        raise PermissionError("P4 fit closed after Compare")
    snapshot = execution_snapshot()
    require_headroom(snapshot, LIMITS)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < LIMITS["minimum_free_gpu_gib"] * 1024**3:
        raise RuntimeError("wait for CUDA headroom; keep recipe unchanged")
    store = RecipeStore(key)
    directory = store.root / f"attempt_{attempt:02d}"
    write_json(directory / "binding.json", {"recipe_id": key, "code_sha256": lock["code_sha256"],
               "implementation_sha256": file_hash(P4 / "implementation.json"), "created_utc": utc_now()}, exclusive=True)
    write_json(directory / "preflight.json", snapshot, exclusive=True)
    watch = OwnWorkerWatch(directory, WATCHDOG_POLICY)
    started = time.monotonic()
    try:
        _, model = module_and_model(key)
        output = directory / "fit"
        choice = train_neural(store, key, model, output, lambda m: predictor_for(key, m, output),
                              device="cuda:0", protocol_path=(store.root / "recipe.json").resolve())
        validate_code_lock()
        if (P4 / "compare_open.json").exists():
            raise PermissionError("Compare opened before all fits finished")
        watch.close()
        watch = None
        fit_outputs = [output / "history.json"]
        config = read(store.root / "recipe.json")
        for epoch in config["neural_common"]["checkpoint_epochs"]:
            fit_outputs.extend([output / f"epoch_{epoch:02d}.pt", output / f"tune_epoch_{epoch:02d}.json"])
            fit_outputs.extend(output / f"tune_epoch_{epoch:02d}" / name for name in ("metrics.json", "predictions.npy", "moments.npz"))
        write_json(P4 / "selections" / f"{key}.json", {
            "recipe_id": key, "choice": choice, "locked_utc": utc_now(),
            "checkpoint": (output / choice["checkpoint"]).relative_to(ROOT).as_posix(),
            "checkpoint_sha256": file_hash(output / choice["checkpoint"]),
            "attempt_dir": directory.relative_to(ROOT).as_posix(),
            "selected_sha256": file_hash(output / "selected.json"),
            "fit_binding_sha256": file_hash(directory / "binding.json"),
            "resource_summary_sha256": file_hash(directory / "resource_summary.json"),
            "fit_output_sha256": {p.relative_to(directory).as_posix(): file_hash(p) for p in fit_outputs},
            "implementation_sha256": file_hash(P4 / "implementation.json"),
        }, exclusive=True)
        return {"recipe": key, "tune": choice["tune"], "wall_seconds": time.monotonic() - started}
    except BaseException as error:
        failure = {"error": str(error), "traceback": traceback.format_exc(), "utc": utc_now()}
        if watch is not None:
            try:
                watch.close()
            except BaseException as final_error:
                failure["resource_finalization_error"] = str(final_error)
        write_json(directory / "failure.json", failure, exclusive=True)
        raise


def selected_recipe(key):
    selected = read(P4 / "selections" / f"{key}.json")
    if (selected["recipe_id"] != key
            or selected["implementation_sha256"] != file_hash(P4 / "implementation.json")):
        raise ValueError("selection belongs to another recipe/implementation")
    attempt = (ROOT / selected["attempt_dir"]).resolve()
    allowed = (P4 / "recipes" / key).resolve()
    if attempt.parent != allowed or not attempt.name.startswith("attempt_"):
        raise ValueError("selection attempt is outside its recipe")
    for name, digest in (("binding.json", selected["fit_binding_sha256"]),
                         ("fit/selected.json", selected["selected_sha256"]),
                         ("resource_summary.json", selected["resource_summary_sha256"])):
        checked_file(name, digest, attempt)
    binding = read(attempt / "binding.json")
    if (binding["recipe_id"] != key
            or binding["implementation_sha256"] != selected["implementation_sha256"]):
        raise ValueError("fit binding differs from selection")
    choice = read(attempt / "fit/selected.json")
    if choice != selected["choice"] or choice["recipe_id"] != key or choice["selection_part"] != "tune":
        raise ValueError("selection does not match the Tune-only trainer choice")
    verify_tune_choice(key, attempt, choice, selected["fit_output_sha256"])
    checkpoint = checked_file(selected["checkpoint"], selected["checkpoint_sha256"])
    if (checkpoint != (attempt / "fit" / choice["checkpoint"]).resolve()
            or choice["checkpoint_sha256"] != selected["checkpoint_sha256"]):
        raise ValueError("selected checkpoint differs from the trainer choice")
    return selected


def verify_tune_choice(key, attempt, choice, artifact_hashes):
    config = read(P4 / "recipes" / key / "recipe.json")
    epochs = config["neural_common"]["checkpoint_epochs"]
    required = ["fit/history.json"]
    for epoch in epochs:
        required.extend([f"fit/epoch_{epoch:02d}.pt", f"fit/tune_epoch_{epoch:02d}.json"])
        required.extend(f"fit/tune_epoch_{epoch:02d}/{name}" for name in ("metrics.json", "predictions.npy", "moments.npz"))
    if set(artifact_hashes) != set(required):
        raise ValueError("Tune selection needs every predeclared checkpoint and its evaluation")
    for name, digest in artifact_hashes.items():
        checked_file(name, digest, attempt)
    history = read(attempt / "fit/history.json")
    if [item["epoch"] for item in history] != list(range(1, config["neural_common"]["epochs"] + 1)):
        raise ValueError("training history did not complete the frozen epoch schedule")
    ids = split_manifest()["memberships"]["tune"]
    ranked = []
    for epoch in epochs:
        directory = attempt / "fit" / f"tune_epoch_{epoch:02d}"
        metrics = read(directory / "metrics.json")
        candidate = read(attempt / "fit" / f"tune_epoch_{epoch:02d}.json")
        checked = _Bases([directory, directory], ids, "tune")
        scores = bootstrap_scores(checked.moments[0], np.arange(len(ids))[None])[0]
        np.testing.assert_allclose([metrics["wp_t0"], metrics["wp_t1"], metrics["wp"]],
                                   [scores[0], scores[1], scores.mean()], atol=2e-14, rtol=0)
        if (metrics["undefined_targets"] or not np.isfinite(metrics["wp"])
                or candidate["epoch"] != epoch or candidate["recipe_id"] != key
                or candidate["tune"] != metrics or history[epoch - 1].get("tune") != metrics):
            raise ValueError("Tune checkpoint scores are inconsistent or undefined")
        checked_file(f"fit/epoch_{epoch:02d}.pt", candidate["checkpoint_sha256"], attempt)
        ranked.append((metrics["wp"], -epoch, metrics))
    best = max(ranked, key=lambda item: item[:2])
    if choice["epoch"] != -best[1] or choice["tune"] != best[2]:
        raise ValueError("selected checkpoint is not the earliest maximum Tune WP")


def open_compare():
    lock = require_review()
    selections = {}
    for key in lock["recipe_order"]:
        path = P4 / "selections" / f"{key}.json"
        selected_recipe(key)
        selections[key] = file_hash(path)
    value = {"created_utc": utc_now(), "selection_sha256": selections,
             "implementation_sha256": file_hash(P4 / "implementation.json"), "role": "compare",
             "development_only": True, "confirm_open": False}
    write_json(P4 / "compare_open.json", value, exclusive=True)
    store = ContinuationStore(preparing=True)
    for number, key in enumerate(store.ids("compare"), 1):
        store.get(key, "X0")
        if number % 64 == 0:
            print(json.dumps({"compare_restored": number}), flush=True)
    write_json(P4 / "compare_ready.json", {"gate_sha256": file_hash(P4 / "compare_open.json"),
               "source_array_hashes": {str(key): store.raw_hash(key) for key in store.ids("compare")},
               "input_array_sha256": store.input_hashes}, exclusive=True)
    return value


def evaluate_recipe(key):
    require_review()
    validate_compare_gate()
    read(P4 / "compare_ready.json")
    configure_runtime("cuda:0")
    selected = selected_recipe(key)
    checkpoint = checked_file(selected["checkpoint"], selected["checkpoint_sha256"])
    _, model = module_and_model(key)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state"])
    model.eval().to("cuda:0")
    directory = P4 / "compare" / key
    receipt_binding = {"recipe_id": key, "implementation_sha256": file_hash(P4 / "implementation.json"),
                       "selection_sha256": file_hash(P4 / "selections" / f"{key}.json"),
                       "checkpoint_sha256": selected["checkpoint_sha256"],
                       "compare_gate_sha256": file_hash(P4 / "compare_open.json"),
                       "compare_ready_sha256": file_hash(P4 / "compare_ready.json")}
    write_json(directory / "start.json", {**receipt_binding, "created_utc": utc_now()}, exclusive=True)
    predictor = predictor_for(key, model, directory)
    try:
        with torch.inference_mode():
            result = evaluate(ContinuationStore(), "compare", predictor, directory)
    finally:
        close = getattr(predictor, "close", None)
        if callable(close):
            close()
    validate_code_lock()
    validate_compare_gate()
    if selected_recipe(key) != selected:
        raise ValueError("selection changed during evaluation")
    write_json(directory / "receipt.json", {**receipt_binding, "completed_utc": utc_now(),
               "start_sha256": file_hash(directory / "start.json"),
               "result_sha256": {name: file_hash(directory / name) for name in ("metrics.json", "predictions.npy", "moments.npz")}}, exclusive=True)
    return result


def verify_evaluation(key):
    directory = P4 / "compare" / key
    receipt = read(directory / "receipt.json")
    selected = selected_recipe(key)
    expected = {"recipe_id": key, "implementation_sha256": file_hash(P4 / "implementation.json"),
                "selection_sha256": file_hash(P4 / "selections" / f"{key}.json"),
                "checkpoint_sha256": selected["checkpoint_sha256"],
                "compare_gate_sha256": file_hash(P4 / "compare_open.json"),
                "compare_ready_sha256": file_hash(P4 / "compare_ready.json")}
    if any(receipt.get(name) != value for name, value in expected.items()):
        raise ValueError("Compare receipt differs from the frozen selected pipeline")
    checked_file("start.json", receipt["start_sha256"], directory)
    start = read(directory / "start.json")
    if any(start.get(name) != value for name, value in expected.items()):
        raise ValueError("Compare started with different bindings")
    if set(receipt["result_sha256"]) != {"metrics.json", "predictions.npy", "moments.npz"}:
        raise ValueError("Compare receipt is incomplete")
    for name, digest in receipt["result_sha256"].items():
        checked_file(name, digest, directory)
    return receipt


def blends_and_summary():
    require_review()
    validate_compare_gate()
    controls = read(P4 / "controls.json")
    for name, digest in controls["artifact_sha256"].items():
        checked_file(name, digest)
    control = ROOT / controls["models"]["P2-GRU-S17"]["compare"]
    lgb = ROOT / controls["models"]["P2-LGB"]["compare"]
    blend_control = ROOT / controls["blend_compare"]
    store = ContinuationStore()
    results = {}
    for key in RECIPES:
        receipt = verify_evaluation(key)
        base = P4 / "compare" / key
        output = P4 / "blends" / key
        bases = _Bases([lgb, base], store.ids("compare"), "compare")
        adapter = _OrderedBlendStore(store, "compare", bases, [0.5, 0.5])
        write_json(output / "provenance.json", {"base_order": ["P2-LGB", key], "weights": [0.5, 0.5],
                   "component_clipping": "before float32 mixing", "bases": bases.provenance}, exclusive=True)
        blend_score = evaluate(adapter, "compare", adapter.predict_sequence, output)
        base_score = read(base / "metrics.json")
        strong_score = read(blend_control / "metrics.json")
        delta = {name: blend_score[name] - strong_score[name] for name in ("wp_t0", "wp_t1", "wp")}
        interval = paired_comparison(output, blend_control)
        results[key] = {"base": base_score, "base_receipt_sha256": file_hash(base / "receipt.json"),
                        "blend": blend_score, "blend_delta": delta,
                        "blend_vs_strong": interval,
                        "base_vs_gru": paired_comparison(base, control),
                        "promote": delta["wp"] > 0 and min(delta["wp_t0"], delta["wp_t1"]) >= 0
                                   and interval["ci95_delta_mean"][0] > 0}
    result = {"stage": "P4", "role": "development_compare", "recipes": results,
              "A2_window_contrast": paired_comparison(P4 / "compare/P4-A2-W1024-S17", P4 / "compare/P4-A2-W256-S17"),
              "A2_window_delta": {name: results["P4-A2-W1024-S17"]["base"][name] - results["P4-A2-W256-S17"]["base"][name]
                                  for name in ("wp_t0", "wp_t1", "wp")},
              "confirm_open": False, "created_utc": utc_now(), "interpretation": "exploratory; independent review pending"}
    validate_code_lock()
    write_json(P4 / "summary.json", result, exclusive=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "prepare", "preflight", "fit", "open-compare", "evaluate", "summary"))
    parser.add_argument("--recipe", choices=RECIPES)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action == "freeze":
        result = freeze()
    elif args.action == "prepare":
        require_review()
        result = prepare_data()
    elif args.action == "preflight":
        require_review()
        result = execution_snapshot()
        require_headroom(result, LIMITS)
    elif args.action in ("fit", "evaluate"):
        if args.recipe is None:
            parser.error("--recipe is required")
        result = fit(args.recipe, args.attempt) if args.action == "fit" else evaluate_recipe(args.recipe)
    elif args.action == "open-compare":
        result = open_compare()
    else:
        result = blends_and_summary()
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

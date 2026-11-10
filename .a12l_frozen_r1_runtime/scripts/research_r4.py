"""Six fixed R4 recipes, one data writer, read-only workers, closed Confirm.

Freeze is a coordinator operation after all model sources are finalized. A
matching independent implementation_review.json must admit subsequent actions.
Historical P2 controls are authenticated without invoking the P2 live-code API.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
# Preserve the established Windows native DLL load order.
import lightgbm
import torch
import numpy as np

from alpha_connectome.research import (
    EVIDENCE, bootstrap_scores, canonical_hash, evaluate, file_hash,
    paired_comparison, utc_now, versions, write_json,
)
from alpha_connectome.research_r4 import (
    R4, SPLIT, RecipeStore, R4Store, assert_fit_open, checked_file, closed_confirm,
    exclusive_slot, prepare_data, read, require_review, split_manifest,
    validate_code_lock, validate_compare_gate, within,
)
from alpha_connectome.research_neural import configure_runtime, state_sha256, train_neural
from alpha_connectome.research_blend import _Bases, _OrderedBlendStore
from research_followup import OwnWorkerWatch, WATCHDOG_POLICY, execution_snapshot, require_headroom

RECIPES = {
    "R4-MINGRU-S17": {"module": "mingru", "representation": "X0"},
    "R4-SSM-S17": {"module": "structured_ssm", "representation": "X0"},
    "R4-GROUP-GRU-S17": {"module": "encoder_gru", "representation": "X0", "kwargs": {"grouped": True}},
    "R4-FLAT-GRU-S17": {"module": "encoder_gru", "representation": "X0", "kwargs": {"grouped": False}},
    "R4-MLP-X1-S17": {"module": "mlp_x1", "representation": "X1"},
    "R4-LGB-X0": {"module": "lgb_x0", "representation": "X0"},
}
LGB = "R4-LGB-X0"
EVALUATION_FILES = ("metrics.json", "predictions.npy", "moments.npz")
LIMITS = {"minimum_available_ram_gib": 8, "minimum_commit_headroom_gib": 8,
          "minimum_free_disk_gib": 16, "minimum_free_gpu_gib": 4,
          "cpu_threads_per_fit": 4, "maximum_concurrent_gpu_fits": 2,
          "maximum_concurrent_lgb_fits": 1}
HISTORICAL_COMMIT = "1846fc52f26aa63b9261e31232d1f0b4cd6d6724"


def module_for(key):
    return importlib.import_module("alpha_connectome.research_" + RECIPES[key]["module"])


def module_and_model(key):
    module = module_for(key)
    return module, module.build_model(seed=17, **RECIPES[key].get("kwargs", {}))


def historical_controls(*, snapshot_git=False):
    """Bind saved artifacts and historical bytes; never compare old code to HEAD."""
    parent = EVIDENCE / "P2"
    split = split_manifest()["memberships"]
    gate, plan, summary = [read(parent / name) for name in
                           ("compare_open.json", "evaluation_plan.json", "catalogue_summary.json")]
    plan_sha = file_hash(parent / "evaluation_plan.json")
    if gate["selection_sha256"]["evaluation_plan"] != plan_sha or summary["evaluation_plan_sha256"] != plan_sha:
        raise ValueError("historical gate/summary plan mismatch")
    old = read(parent / "split.json")["memberships"]
    if any(old[role] != split[role] for role in ("fit", "tune", "compare")):
        raise ValueError("R4 must preserve P2 membership and order")
    paths, sources, git_blobs = set(), {}, {}

    def bind(path, digest=None):
        path = within(ROOT, path)
        if digest is not None:
            checked_file(path, digest)
        paths.add(path)
        return read(path) if path.suffix == ".json" else None

    def source(name, digest):
        key = f"{digest}/{Path(name).as_posix()}"
        if key in sources:
            return
        for root in (parent / "source_snapshot_v2", parent / "source_snapshot",
                     EVIDENCE / "P3/compositions/source_snapshot"):
            candidate = within(root, name)
            if candidate.is_file() and file_hash(candidate) == digest:
                bind(candidate, digest)
                sources[key] = {"path": candidate.relative_to(ROOT).as_posix(), "sha256": digest}
                return
        # Reviewer located these two exact historical blobs in this commit.
        if Path(name).as_posix() not in ("src/alpha_connectome/research_meta.py", "scripts/research_composition.py"):
            raise ValueError(f"missing historical source snapshot: {name}")
        content = subprocess.run(["git", "show", f"{HISTORICAL_COMMIT}:{Path(name).as_posix()}"],
                                 cwd=ROOT, check=True, capture_output=True).stdout
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"historical Git blob mismatch: {name}")
        path = within(R4 / "historical_source_snapshot" / digest, name)
        sources[key] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest,
                        "origin_commit": HISTORICAL_COMMIT, "origin_path": Path(name).as_posix()}
        git_blobs[path] = content

    def references(value):
        if isinstance(value, list):
            for item in value:
                references(item)
        elif isinstance(value, dict):
            if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
                bind(value["path"], value["sha256"])
            for name, item in value.items():
                if name in ("code_sha256", "composition_code_sha256", "source_sha256") and isinstance(item, dict):
                    for path, digest in item.items():
                        relative = within(ROOT, path).relative_to(ROOT).as_posix()
                        if relative.startswith(("src/", "scripts/")):
                            source(relative, digest)
                references(item)

    for name in ("protocol.json", "split.json", "recipes.json", "ready.json", "scaler_X0.npz",
                 "scaler_X1.npz", "weight_mean.npy", "compare_source_arrays.json", "cache_verification.json",
                 "compare_open.json", "evaluation_plan.json", "catalogue_summary.json", "seed17/recipes.json"):
        bind(parent / name)
    verification = read(parent / "cache_verification.json")
    bind(parent / "compare_source_arrays.json", verification["sources"]["compare_source_arrays.json"])
    models = {}
    for key in ("P2-GRU-S17", "P2-MLP-S17", "P2-LGB"):
        selection_path = within(EVIDENCE, plan["report_entries"][key]["selection"])
        selected = bind(selection_path, gate["selection_sha256"][key])
        if file_hash(selection_path) != summary["results"][key]["selection_sha256"]:
            raise ValueError("historical selection/summary mismatch")
        attempt = within(EVIDENCE, selected["attempt_dir"])
        binding = bind(attempt / "binding.json", selected["fit_binding_sha256"])
        if binding["fit_seq_ix"] != split["fit"] or binding["tune_seq_ix"] != split["tune"]:
            raise ValueError("historical attempt membership mismatch")
        references(binding)
        references(selected)
        for name, digest in selected["artifacts"].items():
            bind(within(EVIDENCE, name), digest)
        fit_dir = within(EVIDENCE, selected["model_dir"])
        if key != "P2-LGB":
            prefit = bind(fit_dir / "prefit.json")
            references(prefit)
            bind(parent / "seed17/recipes.json", prefit["protocol_sha256"])
            bind(parent / "split.json", prefit["split_manifest_sha256"])
            for name, digest in prefit["coordinator_provenance"]["file_sha256"].items():
                bind(within(parent / "seed17", name), digest)
            if prefit["fit_ids"] != split["fit"] or prefit["tune_ids"] != split["tune"]:
                raise ValueError("historical prefit membership mismatch")
            bind(fit_dir / "history.json")
            bind(fit_dir / "selected.json")
        else:
            for name in ("lgb_fit.json", "lgb_model.json", "lgb_t0_history.json", "lgb_t1_history.json"):
                references(bind(fit_dir / name))
        evaluations = {"tune": within(EVIDENCE, selected["tune_dir"]),
                       "compare": within(EVIDENCE, plan["report_entries"][key]["evaluation_dir"])}
        for role, directory in evaluations.items():
            _Bases([directory, directory], split[role], role)
            for name in EVALUATION_FILES:
                bind(directory / name)
        if read(evaluations["compare"] / "metrics.json") != summary["results"][key]["compare"]:
            raise ValueError("historical Compare metrics changed")
        models[key] = {"selection": selection_path.relative_to(ROOT).as_posix(),
                       **{r: p.relative_to(ROOT).as_posix() for r, p in evaluations.items()}}
    blend_path = within(EVIDENCE, plan["report_entries"]["C0-LGB"]["selection"])
    blend = bind(blend_path, plan["additional_locks"][blend_path.relative_to(EVIDENCE).as_posix()])
    if (blend["alpha"] != [0.5, 0.5] or blend["base_ids"] != ["P2-LGB", "P2-GRU-S17"]
            or file_hash(blend_path) != summary["results"]["C0-LGB"]["selection_sha256"]):
        raise ValueError("strong historical blend differs from fixed control")
    blend_root = parent / "compositions/blends"
    references(bind(blend_root / "binding.json", blend["binding_sha256"]))
    bind(blend_root / "grids/LGB.json", blend["grid_sha256"])
    for role, directory in {"tune": blend_root / "C0-LGB/tune",
                            "compare": within(EVIDENCE, plan["report_entries"]["C0-LGB"]["evaluation_dir"])}.items():
        _Bases([directory, directory], split[role], role)
        for name in EVALUATION_FILES:
            bind(directory / name)
        references(bind(directory / "provenance.json"))
    blend_compare = within(EVIDENCE, plan["report_entries"]["C0-LGB"]["evaluation_dir"])
    if read(blend_compare / "metrics.json") != summary["results"]["C0-LGB"]["compare"]:
        raise ValueError("strong control Compare metrics changed")
    if snapshot_git:
        for path, content in git_blobs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(content)
            bind(path)
    return {"schema": "research_r4_controls_v1", "models": models,
            "blend_compare": blend_compare.relative_to(ROOT).as_posix(), "historical_sources": sources,
            "artifact_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(paths)},
            "git_snapshot_pending": not snapshot_git and bool(git_blobs), "preprocessing_refit": False}


def recipe_config(key, reference=None):
    config = deepcopy(reference if reference is not None else read(EVIDENCE / "P2/seed17/recipes.json"))
    entry = RECIPES[key]
    config["protocol"].update(id=key, stage="R4", recipe_order=[key], seed=17,
                              split_manifest=SPLIT.relative_to(ROOT).as_posix(), run_permission=True,
                              primary_control="P2-LGB/GRU50/50", external_data_permission="R4 development only")
    config["scaler"]["fit_part"] = "immutable P2 Fit512 scalers; no refit"
    config["execution_binding"] = {"stage": "R4", "root": R4.relative_to(ROOT).as_posix(),
                                    "resource_guards": LIMITS, "budget": "open"}
    config["loss"]["neural_kind"] = "weighted_mse"
    if key == LGB:
        recipe = {**entry, "seed": 17, "spec": module_for(key).recipe_spec(num_threads=4)}
    else:
        module, model = module_and_model(key)
        recipe = {**entry, "seed": 17, "model_module": type(model).__module__,
                  "model_class": type(model).__qualname__, "context_steps": model.context_steps,
                  "input_size": 448 if entry["representation"] == "X1" else 112,
                  "model_source_sha256": file_hash(inspect.getfile(type(model))),
                  "initial_state_sha256": state_sha256(model), "spec": module.SPEC,
                  "parameter_count": sum(p.numel() for p in model.parameters())}
    config["recipes"] = {key: recipe}
    if config["neural_common"]["epochs"] != 10 or config["neural_common"]["checkpoint_epochs"] != [1, 3, 6, 10]:
        raise ValueError("R4 must retain P2 E10/checkpoints1,3,6,10")
    return config


def freeze():
    closed_confirm()
    if (R4 / "implementation.json").exists():
        raise FileExistsError("R4 already frozen")
    split = split_manifest()
    configs = {key: recipe_config(key) for key in RECIPES}
    controls = historical_controls(snapshot_git=True)
    code = [ROOT / "scripts" / name for name in
            ("research_r4.py", "research_followup.py", "research_wave.py", "build_research_gru.py")]
    code += [ROOT / "src/alpha_connectome" / name for name in
             ("research_r4.py", "research_neural.py", "research.py", "research_blend.py", "research_gru.py",
              "research_groups.py", "research_mlp.py", "research_lgb.py", "research_ridge.py", "research_stages.py",
              "native_gru.cpp", "data.py", "features.py", "paths.py", "metric.py")]
    code += [Path(inspect.getfile(module_for(key))) for key in RECIPES]
    code = sorted(set(code))
    code_hashes = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in code}
    for path in code:
        destination = R4 / "source_snapshot" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(path.read_bytes())
    protocol = deepcopy(read(EVIDENCE / "P2/protocol.json"))
    protocol.update(id="research_20261101/R4", memberships=split["memberships"],
                    membership_sha256=split["membership_sha256"], source_manifest_sha256=file_hash(SPLIT),
                    source_p2_ready_sha256=file_hash(EVIDENCE / "P2/ready.json"), preprocessing_refit=False,
                    cache_representations=["X0", "X1"], confirm_open=False, frozen_utc=utc_now(),
                    authorization="user R4 mandate; coordinator admission required")
    protocol.pop("source_recipe_sha256", None)
    write_json(R4 / "protocol.json", protocol, exclusive=True)
    write_json(R4 / "controls.json", controls, exclusive=True)
    artifacts = [SPLIT, R4 / "protocol.json", R4 / "controls.json", EVIDENCE / "source_index.json",
                 ROOT / "configs/pilot_wave1.toml", ROOT / "configs/paths.local.toml"]
    receipt_paths = [ROOT / "artifacts" / name for name in (
        "_r4_mingru/synthetic_receipt.json", "_r4_structured_ssm/synthetic_math.json",
        "_r4_structured_ssm/synthetic_parity.json", "_r4_encoder_gru/synthetic_receipt.json",
        "_r4_mlp_x1/synthetic_receipt.json", "_r4_lgb_x0/synthetic_receipt.json")]
    for path in receipt_paths:
        # Missing model/integration evidence is a freeze blocker.
        read(path)
        destination = R4 / "implementation_checks/models" / path.parent.name / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(path.read_bytes())
        artifacts.append(destination)
    integration = R4 / "implementation_checks/integration/receipt.json"
    if read(integration)["status"] != "PASS":
        raise ValueError("synthetic integration checks must pass before freeze")
    for name, digest in read(integration)["source_sha256"].items():
        if name.startswith(("src/", "scripts/")):
            checked_file(name, digest)
    artifacts.append(integration)
    artifacts.extend(within(ROOT, name) for name in controls["artifact_sha256"])
    core = read(ROOT / "artifacts/_r4_core/receipt.json")
    if core["status"] != "PASS" or core["passed"] != 55 or core["exit_code"] != 0:
        raise ValueError("the existing 55-test core must pass before freeze")
    checked_file("artifacts/_r4_core/pytest.log", core["log_sha256"])
    for name, digest in core["source_sha256"].items():
        checked_file(name, digest)
    for name in ("receipt.json", "pytest.log"):
        destination = R4 / "implementation_checks/core" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write((ROOT / "artifacts/_r4_core" / name).read_bytes())
        artifacts.append(destination)
    for key, config in configs.items():
        root = R4 / "recipes" / key
        write_json(root / "recipe.json", config, exclusive=True)
        write_json(root / "protocol.json", dict(protocol, source_recipe_sha256=file_hash(root / "recipe.json")), exclusive=True)
        artifacts.extend((root / "recipe.json", root / "protocol.json"))
    from alpha_connectome.research_gru import DEFAULT_LIBRARY
    artifacts.extend((DEFAULT_LIBRARY, DEFAULT_LIBRARY.with_suffix(".build.json")))
    lock = {"schema": "research_r4_implementation_v1", "status": "frozen", "created_utc": utc_now(),
            "recipe_order": list(RECIPES), "budget": "open", "resource_guards": LIMITS,
            "watchdog": WATCHDOG_POLICY, "versions": versions(), "split_sha256": file_hash(SPLIT),
            "code_sha256": code_hashes,
            "artifact_sha256": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in artifacts},
            "selection": "Tune global WP; E10, checkpoints1/3/6/10 earliest maximum; LGB300rounds ES30",
            "blends": "five neural + same P2-LGB; LGB-X0 + same P2-GRU; fixed 50/50",
            "contrasts": ["group vs flat GRU", "MLP-X1 vs P2-MLP-X0", "LGB-X0 vs P2-LGB-X1"],
            "confirm_open": False, "interpretation": "development comparisons; no automatic promotion"}
    for name, digest in code_hashes.items():
        checked_file(name, digest)
        checked_file(name, digest, R4 / "source_snapshot")
    write_json(R4 / "implementation.json", lock, exclusive=True)
    return {"status": "frozen_awaiting_independent_review", "sha256": file_hash(R4 / "implementation.json")}


def predictor_for(key, model, evidence):
    actual_device = str(next(model.parameters()).device)
    if actual_device != "cuda:0":
        raise ValueError("R4 checkpoint parity must run against its actual CUDA fit device")
    module = module_for(key)
    predictor = module.make_predictor(model, device="cuda:0")
    try:
        parity = getattr(predictor, "parity", None)
        if parity is None:
            parity = module.check_synthetic_parity(model, steps=20000)
        identity = state_sha256(model)
        path = evidence / f"parity_{identity}.json"
        if not path.exists():
            write_json(path, parity, exclusive=True)
        provenance = dict(getattr(predictor, "provenance", {}))
        provenance.update(model_state_sha256=identity, representation=RECIPES[key]["representation"],
                          checkpoint_device=actual_device, parity_steps=20000,
                          parity_evidence=path.relative_to(ROOT).as_posix(), parity_evidence_sha256=file_hash(path))
        predictor.provenance = provenance
        return predictor
    except BaseException:
        close = getattr(predictor, "close", None)
        if callable(close):
            close()
        raise


def binding_for(key, store):
    lock = require_review("fit")
    assert_fit_open()
    prepared = read(R4 / "prepared_files.json")
    for name, digest in prepared["file_sha256"].items():
        checked_file(name, digest, R4)
    protocol = read(store.root / "protocol.json")
    result = {"stage": "R4", "recipe_id": key, "implementation_sha256": file_hash(R4 / "implementation.json"),
              "code_sha256": lock["code_sha256"], "protocol_sha256": file_hash(store.root / "protocol.json"),
              "source_recipe_sha256": file_hash(store.root / "recipe.json"), "source_manifest_sha256": file_hash(SPLIT),
              "prepared_files_sha256": file_hash(R4 / "prepared_files.json"),
              "fit_seq_ix": store.ids("fit"), "tune_seq_ix": store.ids("tune"),
              "resource_guards": LIMITS}
    if protocol["source_recipe_sha256"] != result["source_recipe_sha256"]:
        raise ValueError("recipe view changed")
    if key == LGB:
        spec = module_for(key).recipe_spec(num_threads=4)
        if spec != read(store.root / "recipe.json")["recipes"][key]["spec"]:
            raise ValueError("LGB recipe differs from freeze")
        result["recipe_spec"] = spec
    return result


def fit(key, attempt):
    if type(attempt) is not int or attempt < 1:
        raise ValueError("attempt must be positive")
    require_review("fit")
    with ExitStack() as stack:
        with exclusive_slot("transition"):
            assert_fit_open()
            if (R4 / "selections" / f"{key}.json").exists():
                raise PermissionError("recipe already selected; no additional fit")
            stack.enter_context(exclusive_slot(key))
            stack.enter_context(exclusive_slot("lgb_fit" if key == LGB else "gpu_fit", 1 if key == LGB else 2))
        snapshot = execution_snapshot()
        require_headroom(snapshot, LIMITS)
        if key != LGB and (not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 4 * 1024**3):
            raise RuntimeError("wait for CUDA headroom")
        store = RecipeStore(key)
        stack.callback(store.close)
        directory = store.root / f"attempt_{attempt:02d}"
        binding = binding_for(key, store)
        write_json(directory / "binding.json", binding, exclusive=True)
        write_json(directory / "preflight.json", snapshot, exclusive=True)
        watch = OwnWorkerWatch(directory, WATCHDOG_POLICY)
        started = time.monotonic()
        try:
            output = directory / "fit"
            if key == LGB:
                model = module_for(key).fit_lgb(store, output, num_threads=4, validate_binding=lambda: binding_for(key, store))
                metrics = evaluate(store, "tune", model.predict_sequence, directory / "tune", representation="X0")
                choice = {"recipe_id": key, "selection_part": "tune", "compare_opened": False,
                          "tune": metrics, "model_manifest_sha256": file_hash(output / "lgb_model.json")}
                write_json(output / "selected.json", choice, exclusive=True)
            else:
                _, model = module_and_model(key)
                choice = train_neural(store, key, model, output, lambda m: predictor_for(key, m, output),
                                      device="cuda:0", protocol_path=(store.root / "recipe.json").resolve())
            if binding_for(key, store) != binding:
                raise ValueError("fit provenance changed")
        finally:
            watch.close()
        files = sorted(p for p in directory.rglob("*") if p.is_file())
        selected = {"recipe_id": key, "choice": choice, "selection_role": "tune", "locked_utc": utc_now(),
                    "attempt_dir": directory.relative_to(ROOT).as_posix(),
                    "fit_binding_sha256": file_hash(directory / "binding.json"),
                    "implementation_sha256": file_hash(R4 / "implementation.json"),
                    "artifact_sha256": {p.relative_to(directory).as_posix(): file_hash(p) for p in files}}
        verify_selection(key, selected)
        write_json(R4 / "selections" / f"{key}.json", selected, exclusive=True)
        return {"recipe": key, "tune": choice["tune"], "wall_seconds": time.monotonic() - started}


def verify_tune_choice(key, attempt, choice):
    config = read(R4 / "recipes" / key / "recipe.json")
    history = read(attempt / "fit/history.json")
    if [item["epoch"] for item in history] != list(range(1, config["neural_common"]["epochs"] + 1)):
        raise ValueError("incomplete epoch history")
    ranked = []
    ids = split_manifest()["memberships"]["tune"]
    for epoch in config["neural_common"]["checkpoint_epochs"]:
        directory = attempt / "fit" / f"tune_epoch_{epoch:02d}"
        metrics = read(directory / "metrics.json")
        candidate = read(attempt / "fit" / f"tune_epoch_{epoch:02d}.json")
        bases = _Bases([directory, directory], ids, "tune")
        scores = bootstrap_scores(bases.moments[0], np.arange(len(ids))[None])[0]
        np.testing.assert_allclose([metrics["wp_t0"], metrics["wp_t1"], metrics["wp"]],
                                   [scores[0], scores[1], scores.mean()], atol=2e-14, rtol=0)
        if (metrics["undefined_targets"] or not np.isfinite(metrics["wp"])
                or candidate["epoch"] != epoch or candidate["recipe_id"] != key
                or candidate["tune"] != metrics or history[epoch - 1].get("tune") != metrics):
            raise ValueError("inconsistent Tune metrics")
        checked_file(f"fit/epoch_{epoch:02d}.pt", candidate["checkpoint_sha256"], attempt)
        verify_parity_binding(key, candidate["predictor_provenance"], candidate["state_sha256"], attempt / "fit")
        ranked.append((metrics["wp"], -epoch, candidate))
    if choice != max(ranked, key=lambda item: item[:2])[2]:
        # Trainer appends aggregate resource accounting after selection.
        winner = max(ranked, key=lambda item: item[:2])[2]
        if any(choice.get(k) != v for k, v in winner.items()):
            raise ValueError("choice is not earliest maximum Tune checkpoint")


def verify_parity_binding(key, provenance, identity, directory):
    if (provenance.get("model_state_sha256") != identity
            or provenance.get("representation") != RECIPES[key]["representation"]
            or provenance.get("checkpoint_device") != "cuda:0" or provenance.get("parity_steps") != 20000):
        raise ValueError("parity provenance differs from selected model/representation")
    path = checked_file(provenance["parity_evidence"], provenance["parity_evidence_sha256"])
    if path != (directory / f"parity_{identity}.json").resolve():
        raise ValueError("parity evidence belongs to another checkpoint/attempt")


def verify_selection(key, selected=None):
    selected = read(R4 / "selections" / f"{key}.json") if selected is None else selected
    if (selected["recipe_id"] != key or selected["selection_role"] != "tune"
            or selected["implementation_sha256"] != file_hash(R4 / "implementation.json")):
        raise ValueError("selection identity mismatch")
    attempt = within(ROOT, selected["attempt_dir"])
    if attempt.parent != (R4 / "recipes" / key).resolve() or not attempt.name.startswith("attempt_"):
        raise ValueError("attempt outside its recipe")
    artifacts = selected["artifact_sha256"]
    required = {"binding.json", "preflight.json", "resource_summary.json", "fit/selected.json"}
    if key == LGB:
        required.update(("fit/lgb_fit.json", "fit/lgb_model.json", "fit/lgb_t0.txt", "fit/lgb_t1.txt",
                         "fit/lgb_t0_history.json", "fit/lgb_t1_history.json"))
        required.update(f"tune/{name}" for name in EVALUATION_FILES)
    else:
        required.update(("fit/initial.pt", "fit/prefit.json", "fit/history.json"))
        for epoch in (1, 3, 6, 10):
            required.update((f"fit/epoch_{epoch:02d}.pt", f"fit/tune_epoch_{epoch:02d}.json"))
            required.update(f"fit/tune_epoch_{epoch:02d}/{name}" for name in EVALUATION_FILES)
    if not required <= set(artifacts):
        raise ValueError("selection receipt omits required artifacts")
    for name, digest in artifacts.items():
        checked_file(name, digest, attempt)
    checked_file("binding.json", selected["fit_binding_sha256"], attempt)
    binding = read(attempt / "binding.json")
    if (binding["recipe_id"] != key or binding["implementation_sha256"] != selected["implementation_sha256"]
            or binding["source_recipe_sha256"] != file_hash(R4 / "recipes" / key / "recipe.json")
            or binding["prepared_files_sha256"] != file_hash(R4 / "prepared_files.json")):
        raise ValueError("attempt binding changed")
    choice = read(attempt / "fit/selected.json")
    if choice != selected["choice"] or choice["selection_part"] != "tune" or choice["compare_opened"] is not False:
        raise ValueError("selection not bound to Tune-only choice")
    if key == LGB:
        manifest = read(attempt / "fit/lgb_model.json")
        if manifest["stage_binding"] != binding or file_hash(attempt / "fit/lgb_model.json") != choice["model_manifest_sha256"]:
            raise ValueError("LGB model provenance changed")
        module_for(key).load_lgb(attempt / "fit")
        spec = read(R4 / "recipes" / key / "recipe.json")["recipes"][key]["spec"]["recipe"]
        for target, entry in enumerate(manifest["targets"]):
            history = read(attempt / "fit" / f"lgb_t{target}_history.json")
            scores = np.asarray(history["tune_global_clipped_wp"], dtype=np.float64)
            if (history["status"] != "completed" or scores.ndim != 1 or not 0 < len(scores) <= spec["num_boost_round"]
                    or not np.isfinite(scores).all() or len(scores) != history["rounds_evaluated"]
                    or entry["best_iteration"] != int(np.argmax(scores)) + 1
                    or entry["best_iteration"] != history["best_iteration"]
                    or entry["best_tune_wp"] != float(scores[entry["best_iteration"] - 1])
                    or entry["rounds_evaluated"] != len(scores)):
                raise ValueError("LGB selection does not match complete earliest-max Tune history")
        _Bases([attempt / "tune"] * 2, split_manifest()["memberships"]["tune"], "tune")
        if choice["tune"] != read(attempt / "tune/metrics.json"):
            raise ValueError("LGB Tune score mismatch")
    else:
        prefit = read(attempt / "fit/prefit.json")
        config = read(R4 / "recipes" / key / "recipe.json")
        if (prefit["protocol_sha256"] != binding["source_recipe_sha256"]
                or prefit["initial_state_sha256"] != config["recipes"][key]["initial_state_sha256"]
                or prefit["coordinator_provenance"]["attempt_sha256"] != selected["fit_binding_sha256"]):
            raise ValueError("neural prefit provenance mismatch")
        checked_file("fit/initial.pt", prefit["initial_file_sha256"], attempt)
        verify_tune_choice(key, attempt, choice)
    return selected


def open_compare():
    lock = require_review("open-compare")
    with exclusive_slot("transition"):
        if list(R4.glob(".gpu_fit_*.lock")) or list(R4.glob(".lgb_fit_*.lock")):
            raise PermissionError("wait for all admitted fit workers to exit")
        selections = {}
        for key in lock["recipe_order"]:
            verify_selection(key)
            selections[key] = file_hash(R4 / "selections" / f"{key}.json")
        gate = {"implementation_sha256": file_hash(R4 / "implementation.json"), "role": "compare",
                "selection_sha256": selections, "confirm_open": False, "created_utc": utc_now()}
        if (R4 / "compare_open.json").exists():
            gate = validate_compare_gate()
            if gate["selection_sha256"] != selections:
                raise ValueError("opened Compare selections changed")
        else:
            write_json(R4 / "compare_open.json", gate, exclusive=True)
    if not (R4 / "compare_ready.json").exists():
        prepare_with_resources("compare")
    return gate


def evaluation_binding(key):
    return {"recipe_id": key, "implementation_sha256": file_hash(R4 / "implementation.json"),
            "selection_sha256": file_hash(R4 / "selections" / f"{key}.json"),
            "compare_gate_sha256": file_hash(R4 / "compare_open.json"),
            "compare_ready_sha256": file_hash(R4 / "compare_ready.json"),
            "representation": RECIPES[key]["representation"]}


def prepare_with_resources(phase):
    require_review("prepare" if phase == "fit_tune" else "open-compare")
    snapshot = execution_snapshot()
    require_headroom(snapshot, dict(LIMITS, minimum_free_disk_gib=55 if phase == "fit_tune" else 32))
    # A fresh telemetry directory also makes explicit recovery observable.
    root = R4 / "preparation_resources" / phase
    for number in range(1, 1000):
        directory = root / f"attempt_{number:02d}"
        try:
            directory.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError("preparation attempt namespace exhausted")
    write_json(directory / "preflight.json", snapshot, exclusive=True)
    watch = OwnWorkerWatch(directory, WATCHDOG_POLICY)
    try:
        return prepare_data(phase)
    finally:
        watch.close()


def evaluate_recipe(key):
    with exclusive_slot("evaluate_" + key), exclusive_slot("lgb_fit" if key == LGB else "gpu_fit", 1 if key == LGB else 2):
        return _evaluate_recipe(key)


def _evaluate_recipe(key):
    require_review("evaluate")
    validate_compare_gate()
    selected = verify_selection(key)
    attempt = within(ROOT, selected["attempt_dir"])
    snapshot = execution_snapshot()
    require_headroom(snapshot, LIMITS)
    if key != LGB:
        configure_runtime("cuda:0")
    directory = R4 / "compare" / key
    binding = evaluation_binding(key)
    write_json(directory / "start.json", dict(binding, created_utc=utc_now()), exclusive=True)
    write_json(directory / "preflight.json", snapshot, exclusive=True)
    watch = OwnWorkerWatch(directory, WATCHDOG_POLICY)
    store, predictor, predictor_provenance = None, None, {}
    try:
        store = R4Store(phase="compare")
        if key == LGB:
            predictor = module_for(key).load_lgb(attempt / "fit").predict_sequence
        else:
            _, model = module_and_model(key)
            choice = selected["choice"]
            path = checked_file(choice["checkpoint"], choice["checkpoint_sha256"], attempt / "fit")
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model_state"])
            if state_sha256(model) != choice["state_sha256"]:
                raise ValueError("loaded selected state mismatch")
            model.eval().to("cuda:0")
            predictor = predictor_for(key, model, directory)
            predictor_provenance = dict(predictor.provenance)
            verify_parity_binding(key, predictor_provenance, choice["state_sha256"], directory)
        result = evaluate(store, "compare", predictor, directory, representation=RECIPES[key]["representation"])
        require_review("evaluate")
        validate_compare_gate()
        if evaluation_binding(key) != binding:
            raise ValueError("evaluation binding changed")
    finally:
        if store is not None:
            store.close()
        close = getattr(predictor, "close", None)
        if callable(close):
            close()
        watch.close()
    write_json(directory / "receipt.json", dict(binding, completed_utc=utc_now(),
        start_sha256=file_hash(directory / "start.json"),
        predictor_provenance=predictor_provenance,
        result_sha256={name: file_hash(directory / name) for name in (*EVALUATION_FILES, "resource_summary.json")}), exclusive=True)
    return result


def verify_evaluation(key):
    directory = R4 / "compare" / key
    receipt, start = read(directory / "receipt.json"), read(directory / "start.json")
    expected = evaluation_binding(key)
    if any(receipt.get(k) != v or start.get(k) != v for k, v in expected.items()):
        raise ValueError("Compare receipt binding mismatch")
    checked_file("start.json", receipt["start_sha256"], directory)
    if set(receipt["result_sha256"]) != set((*EVALUATION_FILES, "resource_summary.json")):
        raise ValueError("Compare receipt incomplete")
    for name, digest in receipt["result_sha256"].items():
        checked_file(name, digest, directory)
    selected = verify_selection(key)
    if key != LGB:
        verify_parity_binding(key, receipt["predictor_provenance"], selected["choice"]["state_sha256"], directory)
    return receipt


def blends_and_summary():
    require_review("summary")
    validate_compare_gate()
    if (R4 / "summary.json").exists():
        raise FileExistsError("R4 summary already completed")
    controls = read(R4 / "controls.json")
    for name, digest in controls["artifact_sha256"].items():
        checked_file(name, digest)
    for key in RECIPES:
        verify_evaluation(key)
    old = {key: within(ROOT, value["compare"]) for key, value in controls["models"].items()}
    strong = within(ROOT, controls["blend_compare"])
    store = R4Store(phase="compare")
    results = {}
    try:
        for key in RECIPES:
            base, output = R4 / "compare" / key, R4 / "blends" / key
            fixed = old["P2-GRU-S17"] if key == LGB else old["P2-LGB"]
            directories = [base, fixed] if key == LGB else [fixed, base]
            names = [key, "P2-GRU-S17"] if key == LGB else ["P2-LGB", key]
            bases = _Bases(directories, store.ids("compare"), "compare")
            adapter = _OrderedBlendStore(store, "compare", bases, [0.5, 0.5])
            write_json(output / "provenance.json", {"base_order": names, "weights": [0.5, 0.5],
                "component_clipping": "before float32 mixing", "bases": bases.provenance,
                "compare_gate_sha256": file_hash(R4 / "compare_open.json"),
                "base_receipt_sha256": file_hash(base / "receipt.json")}, exclusive=True)
            blend_score = evaluate(adapter, "compare", adapter.predict_sequence, output)
            strong_score = read(strong / "metrics.json")
            results[key] = {"base": read(base / "metrics.json"), "blend": blend_score,
                "base_receipt_sha256": file_hash(base / "receipt.json"),
                "blend_artifact_sha256": {n: file_hash(output / n) for n in (*EVALUATION_FILES, "provenance.json")},
                "blend_delta": {n: blend_score[n] - strong_score[n] for n in ("wp_t0", "wp_t1", "wp")},
                "blend_vs_strong": paired_comparison(output, strong)}
        contrasts = {"group_vs_flat": (R4 / "compare/R4-GROUP-GRU-S17", R4 / "compare/R4-FLAT-GRU-S17"),
                     "mlp_x1_vs_x0": (R4 / "compare/R4-MLP-X1-S17", old["P2-MLP-S17"]),
                     "lgb_x0_vs_x1": (R4 / "compare/R4-LGB-X0", old["P2-LGB"])}
        result = {"stage": "R4", "role": "development_compare", "recipes": results,
                  "contrasts": {k: paired_comparison(*paths) for k, paths in contrasts.items()},
                  "implementation_sha256": file_hash(R4 / "implementation.json"),
                  "controls_sha256": file_hash(R4 / "controls.json"), "confirm_open": False,
                  "created_utc": utc_now(), "interpretation": "exploratory; independent review; no automatic expansion"}
        require_review("summary")
        write_json(R4 / "summary.json", result, exclusive=True)
        return result
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("spec", "freeze", "prepare", "preflight", "fit", "open-compare", "evaluate", "summary"))
    parser.add_argument("--recipe", choices=RECIPES)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--threads", type=int, choices=(4,), default=4,
                        help="frozen allocation: exactly four CPU threads per worker")
    args = parser.parse_args()
    if args.action in ("fit", "evaluate") and args.recipe is None:
        parser.error("--recipe is required")
    if args.action == "spec":
        result = {key: recipe_config(key)["recipes"][key] for key in RECIPES}
    elif args.action == "freeze":
        result = freeze()
    elif args.action == "preflight":
        result = execution_snapshot()
        require_headroom(result, LIMITS)
    elif args.action == "prepare":
        result = prepare_with_resources("fit_tune")
    elif args.action == "fit":
        result = fit(args.recipe, args.attempt)
    elif args.action == "open-compare":
        result = open_compare()
    elif args.action == "evaluate":
        result = evaluate_recipe(args.recipe)
    else:
        result = blends_and_summary()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

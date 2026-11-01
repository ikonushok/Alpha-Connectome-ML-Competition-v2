"""Explicit P2/P3 follow-ups using the existing learners and scientific contracts.

The P1 wrappers deliberately bind P1. Later Ridge fits reuse WeightedMoments
directly; neural fits use the shared trainer's explicit-protocol interface.
"""
from __future__ import annotations

import argparse
import ctypes
from copy import deepcopy
import importlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import tomllib
import traceback

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import lightgbm  # First: bind the same SYSTEM32 MSVCP runtime as the tree fit.
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alpha_connectome.research import EVIDENCE, canonical_hash, evaluate, file_hash, utc_now, write_json
from alpha_connectome.research_neural import (
    _validate_explicit_recipe, _validate_explicit_store, configure_runtime,
    state_sha256, train_neural,
)
from alpha_connectome.research_ridge import RidgeModel, WeightedMoments
from alpha_connectome.research_stages import StageStore, memberships_for, prepare_stage, validate_gate
from research_wave import resource_snapshot

NEURAL = ("mlp", "gru", "tcn", "ssm", "attention", "groups")
FAMILIES = (*NEURAL, "lgb")


def execution_snapshot():
    """Add worker memory and system commit to the existing GPU admission check."""
    snapshot = resource_snapshot()
    snapshot.update(worker_snapshot())
    return snapshot


def worker_snapshot():
    """Measure this worker, including mapped RSS and private memory separately."""
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    *[(name, ctypes.c_ulonglong) for name in
                      ("total", "available", "total_page", "available_page",
                       "total_virtual", "available_virtual", "extended")]]
    class Performance(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), *[(name, ctypes.c_size_t) for name in
            ("commit_total", "commit_limit", "commit_peak", "physical_total",
             "physical_available", "system_cache", "kernel_total", "kernel_paged",
             "kernel_nonpaged", "page_size")],
            ("handles", ctypes.c_ulong), ("processes", ctypes.c_ulong), ("threads", ctypes.c_ulong)]
    class Process(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                    *[(name, ctypes.c_size_t) for name in
                      ("peak_rss", "rss", "peak_pool_paged", "pool_paged",
                       "peak_pool_nonpaged", "pool_nonpaged", "pagefile", "peak_pagefile", "private")]]
    memory, performance, process = Memory(), Performance(), Process()
    memory.length, performance.cb, process.cb = map(ctypes.sizeof, (memory, performance, process))
    kernel, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    if (not kernel.GlobalMemoryStatusEx(ctypes.byref(memory))
            or not psapi.GetPerformanceInfo(ctypes.byref(performance), performance.cb)
            or not psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(process), process.cb)):
        raise OSError("worker resource measurement failed")
    return {"utc": utc_now(), "pid": os.getpid(), "process_cpu_seconds": time.process_time(),
            "ram_available_bytes": memory.available,
            "commit_headroom_bytes": (performance.commit_limit - performance.commit_total) * performance.page_size,
            "disk_free_bytes": shutil.disk_usage(ROOT).free,
            "rss_bytes": process.rss, "lifetime_peak_rss_bytes": process.peak_rss,
            "private_bytes": process.private}


WATCHDOG_POLICY = {"sample_seconds": 5, "minimum_ram_gib": 4, "minimum_commit_gib": 4,
                   "consecutive_low_memory_samples": 3, "minimum_disk_gib": 8}


def resource_stop_reason(sample, consecutive, policy):
    low = (sample["ram_available_bytes"] < policy["minimum_ram_gib"] * 1024**3
           or sample["commit_headroom_bytes"] < policy["minimum_commit_gib"] * 1024**3)
    consecutive = consecutive + 1 if low else 0
    if sample["disk_free_bytes"] < policy["minimum_disk_gib"] * 1024**3:
        return "disk safety reserve exhausted", consecutive
    if consecutive >= policy["consecutive_low_memory_samples"]:
        return "sustained RAM/commit safety reserve exhaustion", consecutive
    return None, consecutive


class OwnWorkerWatch:
    """Stop only this owned process; preserve a ledger if native allocation is unsafe."""
    def __init__(self, directory, policy):
        if policy != WATCHDOG_POLICY:
            raise ValueError("watchdog policy differs from the frozen implementation")
        self.directory, self.policy = Path(directory), policy
        self.done, self.samples, self.consecutive = threading.Event(), [], 0
        self.started = time.monotonic()
        self.stream = (self.directory / "resource_samples.jsonl").open("x", encoding="utf-8")
        try:
            self.sample()
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
        except BaseException:
            self.stream.close()
            raise

    def sample(self, *, periodic=True):
        sample = worker_snapshot()
        self.stream.write(json.dumps(sample, allow_nan=False) + "\n")
        self.stream.flush()
        self.samples.append(sample)
        if periodic:
            reason, self.consecutive = resource_stop_reason(sample, self.consecutive, self.policy)
        else:
            # Final telemetry must not shorten the five-second memory cadence.
            reason = ("disk safety reserve exhausted"
                      if sample["disk_free_bytes"] < self.policy["minimum_disk_gib"] * 1024**3 else None)
        if reason:
            write_json(self.directory / "resource_stop.json", {"reason": reason, "sample": sample,
                       "policy": self.policy, "action": "exit owned worker only, no alternate recipe"}, exclusive=True)
            self.stream.close()
            os._exit(75)

    def run(self):
        try:
            while not self.done.wait(self.policy["sample_seconds"]):
                self.sample()
        except BaseException as error:
            try:
                write_json(self.directory / "resource_stop.json", {"reason": "resource monitor failed",
                           "error": str(error), "pid": os.getpid(), "utc": utc_now()}, exclusive=True)
            finally:
                os._exit(76)

    def close(self):
        self.done.set()
        self.thread.join()
        try:
            self.sample(periodic=False)
        finally:
            self.stream.close()
        write_json(self.directory / "resource_summary.json", {
            "pid": os.getpid(), "samples": len(self.samples), "wall_seconds": time.monotonic() - self.started,
            "worker_process_cpu_seconds": self.samples[-1]["process_cpu_seconds"] - self.samples[0]["process_cpu_seconds"],
            "lifetime_peak_rss_bytes": self.samples[-1]["lifetime_peak_rss_bytes"],
            "sampled_max_private_bytes": max(s["private_bytes"] for s in self.samples),
            "minimum_ram_available_bytes": min(s["ram_available_bytes"] for s in self.samples),
            "minimum_commit_headroom_bytes": min(s["commit_headroom_bytes"] for s in self.samples),
            "minimum_disk_free_bytes": min(s["disk_free_bytes"] for s in self.samples),
            "private_peak_scope": "sampled every 5s; not a lifetime private peak",
            "policy": self.policy}, exclusive=True)


def require_headroom(snapshot, requirements):
    """Instantaneous safety reserves, independent of the user's open budget."""
    fields = {"minimum_available_ram_gib": "ram_available_bytes",
              "minimum_commit_headroom_gib": "commit_headroom_bytes",
              "minimum_free_disk_gib": "disk_free_bytes"}
    for requirement, field in fields.items():
        value = requirements[requirement]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"invalid resource requirement: {requirement}")
        if snapshot[field] < value * 1024**3:
            raise RuntimeError(f"wait for {requirement} >= {value}; recipe remains unchanged")


def module_for(family):
    return importlib.import_module("alpha_connectome.research_" + family)


def source_paths(family):
    names = {"research.py", "research_stages.py", "research_ridge.py", "metric.py",
             "features.py", "paths.py", "data.py"}
    if family in NEURAL:
        names.update(("research_neural.py", "research_mlp.py", f"research_{family}.py"))
    if family == "lgb":
        names.add("research_lgb.py")
    paths = [Path(__file__).resolve(), ROOT / "scripts/research_wave.py",
             *[ROOT / "src/alpha_connectome" / name for name in sorted(names)]]
    if family == "gru":
        paths += [ROOT / "src/alpha_connectome/native_gru.cpp", ROOT / "scripts/build_research_gru.py"]
    return paths


def prepare(stage, families, epochs, seeds):
    root = EVIDENCE / stage
    if (root / "recipes.json").exists():
        raise FileExistsError("stage recipe already frozen")
    if not families or any(family not in FAMILIES for family in families) or len(families) != len(set(families)):
        raise ValueError("provide unique, explicit learner families")
    if epochs not in (3, 10) or seeds not in ([17], [17, 19]):
        raise ValueError("explicit duration/seeds must match the implemented trainer contract")
    if stage == "P3" and seeds != [17, 19]:
        raise ValueError("P3 requires both seeds fixed before Confirm")
    linear_controls = ["R0", "R1"]
    decision_binding = {}
    if stage == "P3":
        decision_path = EVIDENCE / "P2/decision.json"
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        plan = decision.get("p3_plan", {})
        linear_controls = plan.get("linear_controls")
        if (decision.get("status") != "frozen" or plan.get("families") != families
                or plan.get("epochs") != epochs or plan.get("seeds") != seeds
                or not isinstance(linear_controls, list)
                or any(name not in ("R0", "R1") for name in linear_controls)
                or len(linear_controls) != len(set(linear_controls))
                or not isinstance(plan.get("secondary_comparisons"), list)
                or len(plan["secondary_comparisons"]) > 2):
            raise ValueError("P3 arguments differ from the frozen P2 decision")
        if "lgb" in families and "P3-LGB" not in module_for("lgb").RECIPE_STAGES:
            raise ValueError("P3 decision needs a separately implemented LGB adapter")
        execution = plan["execution"]
        if execution["watchdog"] != WATCHDOG_POLICY:
            raise ValueError("P3 watchdog policy differs from the supported execution contract")
        preparation_preflight = execution_snapshot()
        require_headroom(preparation_preflight, execution["prepare"])
        active_members = {role: ids for role, ids in memberships_for("P3").items()
                          if role in ("fit", "tune", "confirm")}
        if (plan["memberships"] != active_members
                or plan["membership_sha256"] != canonical_hash(active_members)
                or plan["parent_manifest_sha256"] != file_hash(ROOT / "configs/pilot_wave1_split.json")
                or decision["parameter_source"]["sha256"] != file_hash(ROOT / "configs/pilot_wave1.toml")):
            raise ValueError("P3 memberships or parameter source differ from the frozen decision")
        decision_binding = {"p2_decision_sha256": file_hash(decision_path), "p3_plan": plan}
    with (ROOT / "configs/pilot_wave1.toml").open("rb") as stream:
        recipe = tomllib.load(stream)
    recipe["protocol"].update(id=f"research_{stage}_followup_v1", stage=stage,
                              status="frozen", run_permission=True, seed=17,
                              split_manifest=(root / "split.json").relative_to(ROOT).as_posix(),
                              declared_seeds=seeds, **decision_binding)
    recipe["neural_common"]["epochs"] = epochs
    recipe["neural_common"]["checkpoint_epochs"] = [i for i in (1, 3, 6, 10) if i <= epochs]
    recipe["scaler"]["fit_part"] = f"{stage} Fit only; independently refitted, complete sequences"
    recipe["recipes"] = {}
    for family in (*linear_controls, *families):
        for seed in (seeds if family in NEURAL else [17]):
            recipe_id = f"{stage}-{family.upper()}" + (f"-S{seed}" if family in NEURAL else "")
            paths = source_paths(family)
            entry = {"family": family, "seed": seed,
                     "representation": "X1" if family in ("R1", "lgb") else "X0",
                     "code_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths}}
            if stage == "P3":
                entry["execution"] = deepcopy(execution["lgb" if family == "lgb" else "other_fit"])
            if family in NEURAL:
                model = module_for(family).build_model(seed=seed)
                entry.update(model_module=type(model).__module__, model_class=type(model).__qualname__,
                             context_steps=model.context_steps,
                             model_source_sha256=file_hash(inspect.getfile(type(model))),
                             initial_state_sha256=state_sha256(model))
            elif family == "lgb":
                with (ROOT / "configs/pilot_wave1.toml").open("rb") as stream:
                    entry["original_recipe"] = tomllib.load(stream)["recipes"]["W1-LGB"]
            else:
                entry.update(ridge_lambda=0.001, fit_intercept=True, intercept_penalty=0,
                             solver="existing WeightedMoments float64 weighted centered Cholesky",
                             prediction_dtype="float32")
            recipe["recipes"][recipe_id] = entry
    recipe["protocol"]["recipe_order"] = list(recipe["recipes"])
    if stage == "P3":
        write_json(root / "preparation_preflight.json", preparation_preflight, exclusive=True)
    write_json(root / "recipes.json", recipe, exclusive=True)
    snapshot = {}
    for entry in recipe["recipes"].values():
        for name, digest in entry["code_sha256"].items():
            destination = root / "source_snapshot" / name
            if name not in snapshot:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, destination)
                snapshot[name] = digest
    write_json(root / "source_snapshot/sha256.json", snapshot, exclusive=True)
    ready = prepare_stage(stage, root / "recipes.json")
    # Every seed has its own explicit trainer protocol but the same stage inputs.
    base_protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    for seed in seeds:
        view_root = root / f"seed{seed}"
        chosen = deepcopy(recipe)
        chosen["protocol"].update(id=f"{recipe['protocol']['id']}/seed{seed}", seed=seed)
        chosen["data"]["neural_epoch_order"] = chosen["data"]["neural_epoch_order"].replace("\\n17\\n", f"\\n{seed}\\n")
        chosen["neural_common"]["initialization_rng"] = chosen["neural_common"]["initialization_rng"].replace("manual_seed(17)", f"manual_seed({seed})")
        write_json(view_root / "recipes.json", chosen, exclusive=True)
        protocol = deepcopy(base_protocol)
        protocol["source_recipe_sha256"] = file_hash(view_root / "recipes.json")
        write_json(view_root / "protocol.json", protocol, exclusive=True)
        for name in ("scaler_X0.npz", "scaler_X1.npz", "weight_mean.npy"):
            shutil.copy2(root / name, view_root / name)
        view_ready = deepcopy(ready)
        view_ready["protocol_sha256"] = file_hash(view_root / "protocol.json")
        write_json(view_root / "ready.json", view_ready, exclusive=True)
    return {"stage": stage, "recipe_count": len(recipe["recipes"]),
            "recipe_sha256": file_hash(root / "recipes.json"), "preparation_seconds": ready["wall_seconds"]}


class TrainingStore:
    """A seed-specific trainer binding backed by the same stage data and scaler."""
    def __init__(self, stage, seed):
        self.base = StageStore(stage)
        self.stage = stage
        self.root = self.base.root / f"seed{seed}"
        self.protocol = json.loads((self.root / "protocol.json").read_text(encoding="utf-8"))
        self.weight_mean, self.scalers = self.base.weight_mean, self.base.scalers
        if self.protocol["memberships"] != self.base.protocol["memberships"]:
            raise ValueError("seed view changed membership")

    def ids(self, role):
        return self.base.ids(role)

    def get(self, seq_ix, representation="X0"):
        return self.base.get(seq_ix, representation)

    def iter_sequences(self, role, representation="X0"):
        return self.base.iter_sequences(role, representation)


def get_recipe(stage, recipe_id):
    root = EVIDENCE / stage
    document = json.loads((root / "recipes.json").read_text(encoding="utf-8"))
    entry = document["recipes"][recipe_id]
    for name, digest in entry["code_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"source changed after freeze: {name}")
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol["source_recipe_sha256"] != file_hash(root / "recipes.json"):
        raise ValueError("stage recipes changed")
    return entry


def fit(stage, recipe_id, attempt):
    root = EVIDENCE / stage
    if any((root / f"{role}_open.json").exists() for role in ("meta", "compare", "confirm")):
        raise PermissionError("base fit is closed after downstream data open")
    entry = get_recipe(stage, recipe_id)
    preflight = execution_snapshot() if stage == "P3" else resource_snapshot()
    if stage == "P3":
        require_headroom(preflight, entry["execution"])
    minimum_ram = 32 if entry["family"] == "lgb" else 6
    if preflight["ram_available_bytes"] < minimum_ram * 1024**3 or preflight["disk_free_bytes"] < 10 * 1024**3:
        raise RuntimeError("wait for enough RAM/disk headroom")
    directory = root / f"seed{entry['seed']}" / recipe_id / f"attempt_{attempt:02d}"
    store = TrainingStore(stage, entry["seed"])
    family = "ridge_x1" if entry["family"] == "R1" else entry["family"]
    started_utc = utc_now()
    binding = {"recipe_id": recipe_id, "entry": entry, "code_sha256": entry["code_sha256"],
               "protocol_sha256": file_hash(root / "protocol.json"),
               "recipes_sha256": file_hash(root / "recipes.json"), "created_utc": started_utc,
               "stage": stage, "family": family, "seed": entry["seed"], "started_utc": started_utc,
               "fit_seq_ix": store.ids("fit"), "tune_seq_ix": store.ids("tune")}
    write_json(directory / "binding.json", binding, exclusive=True)
    write_json(directory / "preflight.json", preflight, exclusive=True)
    started, cpu_started = time.monotonic(), time.process_time()
    model_dir = directory / "fit"
    watch = None
    try:
        if stage == "P3":
            decision = json.loads((EVIDENCE / "P2/decision.json").read_text(encoding="utf-8"))
            watch = OwnWorkerWatch(directory, decision["p3_plan"]["execution"]["watchdog"])
        if entry["family"] in NEURAL:
            module = module_for(entry["family"])
            model = module.build_model(seed=entry["seed"])
            def factory(fitted):
                predictor = module.make_predictor(fitted, device="cuda:0")
                # GRU factory already requires the single C++ kernel parity.
                if entry["family"] != "gru":
                    inputs, _, _ = store.get(store.ids("fit")[0], "X0")
                    full, _ = fitted.forward_chunk(torch.tensor(inputs[None], device="cuda:0"), None)
                    expected, actual = full[0].cpu().numpy(), predictor(inputs)
                    atol = 2e-6 if entry["family"] in ("groups", "mlp", "tcn") else 2e-5
                    rtol = 2e-5 if entry["family"] in ("groups", "mlp", "tcn") else 2e-4
                    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
                    parity = {"rows": len(inputs), "max_abs_error": float(np.max(np.abs(actual - expected))),
                              "atol": atol, "rtol": rtol}
                    if entry["family"] == "ssm":
                        parity["synthetic_serial"] = module.check_synthetic_parity(fitted)
                    write_json(model_dir / f"parity_{state_sha256(fitted)}.json", parity, exclusive=True)
                return predictor
            choice = train_neural(store, recipe_id, model, model_dir, factory, device="cuda:0",
                                  protocol_path=(store.root / "recipes.json").resolve())
            artifacts = [model_dir / "selected.json", model_dir / choice["checkpoint"]]
            tune_dir = model_dir / f"tune_epoch_{choice['epoch']:02d}"
        elif entry["family"] == "lgb":
            module = module_for("lgb")
            # The tree adapter checks the shared stage protocol, not a seed view.
            tree_store = store.base
            model = module.fit_lgb(tree_store, model_dir, recipe_id=recipe_id)
            tune_dir = directory / "tune"
            scores = evaluate(tree_store, "tune", model.predict_sequence, tune_dir, "X1")
            choice = {"rule": "frozen early stopping on Tune", "tune": scores,
                      "best_iterations": list(model.best_iterations)}
            artifacts = [model_dir / name for name in ("lgb_model.json", "lgb_t0.txt", "lgb_t1.txt")]
        else:
            model_dir.mkdir(parents=True)
            representation = entry["representation"]
            moments = WeightedMoments(448 if representation == "X1" else 112)
            for seq_ix, x, y, mask in store.iter_sequences("fit", representation):
                for start in range(0, len(x), 4096):
                    moments.update(x[start:start + 4096], y[start:start + 4096], mask[start:start + 4096])
            np.testing.assert_allclose(moments.sum_w / moments.rows, store.weight_mean, rtol=2e-7, atol=0)
            coefficients, intercept = moments.solve(entry["ridge_lambda"])
            model = RidgeModel(representation, coefficients.astype(np.float32), intercept.astype(np.float32))
            np.savez(model_dir / "moments.npz", **moments.arrays())
            np.savez(model_dir / "weights.npz", coefficients=model.coefficients, intercept=model.intercept,
                     coefficients_float64=coefficients, intercept_float64=intercept)
            write_json(model_dir / "manifest.json", {"recipe_id": recipe_id, "entry": entry,
                       "fit_seq_ix": store.ids("fit"), "fit_rows": moments.rows,
                       "input_rows": moments.input_rows, "weights_sha256": file_hash(model_dir / "weights.npz")}, exclusive=True)
            tune_dir = directory / "tune"
            scores = evaluate(store, "tune", model.predict_sequence, tune_dir, representation)
            choice = {"rule": "single predeclared weighted closed-form solution", "tune": scores}
            artifacts = [model_dir / "weights.npz", model_dir / "manifest.json"]
        checkpoint = model_dir / choice["checkpoint"] if entry["family"] in NEURAL else artifacts[0]
        if entry["family"] in ("R0", "R1"):
            checkpoint = model_dir / "weights.npz"
        selection = {"recipe_id": recipe_id, "entry": entry, "choice": choice, "locked_utc": utc_now(),
                     "stage": stage, "family": family, "seed": entry["seed"], "selection_role": "tune",
                     "fit_binding_sha256": file_hash(directory / "binding.json"),
                     "checkpoint": {"path": checkpoint.relative_to(ROOT).as_posix(), "sha256": file_hash(checkpoint)},
                     "attempt_dir": directory.relative_to(EVIDENCE).as_posix(),
                     "model_dir": model_dir.relative_to(EVIDENCE).as_posix(),
                     "tune_dir": tune_dir.relative_to(EVIDENCE).as_posix(),
                     "artifacts": {path.relative_to(EVIDENCE).as_posix(): file_hash(path) for path in artifacts}}
        if watch is not None:
            final_watch, watch = watch, None
            final_watch.close()
        write_json(root / "selections" / f"{recipe_id}.json", selection, exclusive=True)
        resources = {"wall_seconds": time.monotonic() - started, "process_cpu_seconds": time.process_time() - cpu_started}
        write_json(directory / "completion.json", {"status": "selected", **resources}, exclusive=True)
        return {"recipe_id": recipe_id, "tune": choice["tune"], "resources": resources}
    except BaseException as error:
        failure = {"error": str(error), "traceback": traceback.format_exc(),
                   "wall_seconds": time.monotonic() - started, "created_utc": utc_now()}
        if watch is not None:
            try:
                watch.close()
            except BaseException as close_error:
                failure["resource_finalization_error"] = str(close_error)
        write_json(directory / "failure.json", failure, exclusive=True)
        raise


def preflight(stage):
    root = EVIDENCE / stage
    document = json.loads((root / "recipes.json").read_text(encoding="utf-8"))
    checked = []
    for recipe_id in document["recipes"]:
        entry = get_recipe(stage, recipe_id)
        store = TrainingStore(stage, entry["seed"])
        if entry["family"] in NEURAL:
            path = store.root / "recipes.json"
            protocol = json.loads(path.read_text(encoding="utf-8"))
            model = module_for(entry["family"]).build_model(seed=entry["seed"])
            _validate_explicit_recipe(protocol, recipe_id, model)
            split = ROOT / protocol["protocol"]["split_manifest"]
            _validate_explicit_store(store, protocol, file_hash(path), split, file_hash(split))
        checked.append(recipe_id)
    return {"checked": checked, "real_fit": False, "resources": resource_snapshot()}


def selected(stage, recipe_id):
    for role in ("meta", "compare", "confirm"):
        if (EVIDENCE / stage / f"{role}_open.json").exists():
            validate_gate(EVIDENCE / stage, role)
    entry = get_recipe(stage, recipe_id)
    path = EVIDENCE / stage / "selections" / f"{recipe_id}.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["entry"] != entry:
        raise ValueError("selection does not match the frozen entry")
    for name, digest in result["artifacts"].items():
        if file_hash(EVIDENCE / name) != digest:
            raise ValueError("selected model artifact changed")
    return result


def load_predictor(stage, recipe_id):
    selection = selected(stage, recipe_id)
    entry, model_dir = selection["entry"], EVIDENCE / selection["model_dir"]
    if entry["family"] in NEURAL:
        configure_runtime("cuda:0")
        module = module_for(entry["family"])
        model = module.build_model(seed=entry["seed"])
        checkpoint = torch.load(model_dir / selection["choice"]["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state"])
        model.to("cuda:0").eval()
        return module.make_predictor(model, device="cuda:0")
    if entry["family"] == "lgb":
        return module_for("lgb").load_lgb(model_dir).predict_sequence
    with np.load(model_dir / "weights.npz", allow_pickle=False) as values:
        model = RidgeModel(entry["representation"], values["coefficients"], values["intercept"])
    return model.predict_sequence


def open_role(stage, role):
    root = EVIDENCE / stage
    store = StageStore(stage)
    roles = ("meta_fit", "meta_tune") if role == "meta" else (role,)
    for current_role in roles:
        store.ids(current_role)  # Reject unavailable roles before creating a gate.
    document = json.loads((root / "recipes.json").read_text(encoding="utf-8"))
    hashes = {}
    for recipe_id in document["recipes"]:
        selected(stage, recipe_id)
        hashes[recipe_id] = file_hash(root / "selections" / f"{recipe_id}.json")
    details = {}
    if role == "meta":
        meta = json.loads((root / "meta_protocol.json").read_text(encoding="utf-8"))
        details = {"meta_protocol_sha256": file_hash(root / "meta_protocol.json"),
                   "base_selection_sha256": meta["base_selection_sha256"]}
    if role in ("compare", "confirm"):
        decision = json.loads((root / "evaluation_plan.json").read_text(encoding="utf-8"))
        for name, digest in decision["additional_locks"].items():
            if file_hash(EVIDENCE / name) != digest:
                raise ValueError("an additional pipeline choice changed")
        hashes["evaluation_plan"] = file_hash(root / "evaluation_plan.json")
        details["meta_selection_sha256"] = decision.get("meta_selection_sha256", {})
    gate = {"opened_utc": utc_now(), "selection_sha256": hashes, **details}
    validate_gate(root, role, gate)
    write_json(root / f"{role}_open.json", gate, exclusive=True)
    for current_role in roles:
        for number, seq_ix in enumerate(store.ids(current_role), 1):
            for representation in ("X0", "X1"):
                store.get(seq_ix, representation)
            if number % 128 == 0:
                print(json.dumps({"stage": stage, "role": current_role, "cached": number}), flush=True)
    return {"stage": stage, "opened": role}


def evaluate_role(stage, recipe_id, role):
    validate_gate(EVIDENCE / stage, "meta" if role.startswith("meta_") else role)
    selection = selected(stage, recipe_id)
    predictor = load_predictor(stage, recipe_id)
    try:
        return evaluate(StageStore(stage), role, predictor, EVIDENCE / selection["attempt_dir"] / role,
                        selection["entry"]["representation"])
    finally:
        close = getattr(predictor, "close", None)
        if callable(close):
            close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "fit", "open", "evaluate"))
    parser.add_argument("--stage", choices=("P2", "P3"), required=True)
    parser.add_argument("--families", nargs="+", choices=FAMILIES)
    parser.add_argument("--epochs", type=int, choices=(3, 10))
    parser.add_argument("--seeds", type=int, nargs="+", choices=(17, 19))
    parser.add_argument("--recipe")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--role", choices=("meta", "meta_fit", "meta_tune", "compare", "confirm"))
    args = parser.parse_args()
    if args.action == "prepare":
        if not args.families or not args.epochs or not args.seeds:
            parser.error("prepare requires explicit --families --epochs --seeds")
        result = prepare(args.stage, args.families, args.epochs, args.seeds)
    elif args.action == "preflight":
        result = preflight(args.stage)
    elif args.action == "fit":
        if not args.recipe:
            parser.error("fit requires --recipe")
        result = fit(args.stage, args.recipe, args.attempt)
    elif args.action == "open":
        if args.role not in ("meta", "compare", "confirm"):
            parser.error("open requires --role meta|compare|confirm")
        result = open_role(args.stage, args.role)
    else:
        if not args.recipe or args.role not in ("meta_fit", "meta_tune", "compare", "confirm"):
            parser.error("evaluate requires --recipe and an evaluation --role")
        result = evaluate_role(args.stage, args.recipe, args.role)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

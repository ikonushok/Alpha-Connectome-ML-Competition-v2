"""Run the frozen P1 research through one data/scaler/scorer and selection barrier."""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.research import (
    EVIDENCE, ResearchStore, bind_attempt, evaluate, file_hash, lock_selection,
    open_compare, paired_comparison, prepare_research, utc_now, write_json,
)

RECIPES = ("W1-R0", "W1-R1", "W1-LGB", "W1-MLP", "W1-GRU", "W1-TCN")
FAMILIES = {"W1-R0": "ridge", "W1-R1": "ridge", "W1-LGB": "lgb",
            "W1-MLP": "mlp", "W1-GRU": "gru", "W1-TCN": "tcn"}


def resource_snapshot():
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong), ("available_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                    ("extended", ctypes.c_ulonglong)]
    state = Memory()
    state.length = ctypes.sizeof(state)
    if os.name != "nt" or not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        raise RuntimeError("Windows memory preflight failed")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    processes = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                "--format=csv"], capture_output=True, text=True, check=True)
    return {"utc": utc_now(), "pid": os.getpid(), "logical_cpus": os.cpu_count(),
            "ram_total_bytes": state.total, "ram_available_bytes": state.available,
            "disk_free_bytes": shutil.disk_usage(ROOT).free,
            "gpu_csv": gpu.stdout.strip(), "gpu_processes_csv": processes.stdout.strip()}


def _module(recipe):
    return importlib.import_module("alpha_connectome.research_" + FAMILIES[recipe])


def _sources(recipe):
    paths = [Path(__file__), ROOT / "src/alpha_connectome" / f"research_{FAMILIES[recipe]}.py"]
    paths.extend(ROOT / "src/alpha_connectome" / name for name in
                 ("research.py", "metric.py", "features.py", "data.py", "paths.py"))
    if recipe in ("W1-MLP", "W1-GRU", "W1-TCN"):
        paths.append(ROOT / "src/alpha_connectome/research_neural.py")
    if recipe == "W1-GRU":
        paths.extend([ROOT / "src/alpha_connectome/native_gru.cpp", ROOT / "scripts/build_research_gru.py"])
    return paths


def fit(recipe, attempt):
    preflight = resource_snapshot()
    # Admission reserves are instantaneous safety headroom, not a fixed budget.
    minimum_ram = 24 if recipe == "W1-LGB" else 6
    if preflight["ram_available_bytes"] < minimum_ram * 1024**3:
        raise RuntimeError("insufficient current RAM; defer this fit, keep recipe unchanged")
    if preflight["disk_free_bytes"] < 20 * 1024**3:
        raise RuntimeError("insufficient current disk headroom")
    module = _module(recipe)
    output = bind_attempt(recipe, _sources(recipe), attempt=attempt)
    write_json(output / "preflight.json", preflight, exclusive=True)
    started, cpu_started = time.monotonic(), time.process_time()
    try:
        store = ResearchStore()
        model_dir = output / "fit"
        representation = "X1" if recipe in ("W1-R1", "W1-LGB") else "X0"
        if recipe in ("W1-R0", "W1-R1"):
            model = module.fit_ridge(store, representation, model_dir)
            scores = evaluate(store, "tune", model.predict_sequence, output / "tune", representation)
            choice = {"rule": "single closed-form solution", "tune": scores}
            artifacts = [model_dir / "weights.npz", model_dir / "manifest.json"]
        elif recipe == "W1-LGB":
            model = module.fit_lgb(store, model_dir)
            scores = evaluate(store, "tune", model.predict_sequence, output / "tune", representation)
            choice = json.loads((model_dir / "lgb_model.json").read_text(encoding="utf-8"))
            choice["tune"] = scores
            artifacts = [model_dir / name for name in ("lgb_model.json", "lgb_t0.txt", "lgb_t1.txt")]
        else:
            from alpha_connectome.research_neural import train_neural
            model = module.build_model(seed=17)
            factory = lambda fitted: module.make_predictor(fitted, device="cuda:0")
            choice = train_neural(store, recipe, model, model_dir, factory, device="cuda:0",
                                  provenance={"attempt_binding_sha256": file_hash(output / "binding.json")})
            artifacts = [model_dir / "selected.json", model_dir / choice["checkpoint"]]
        selection = {"model_dir": str(model_dir.relative_to(EVIDENCE)),
                     "attempt_dir": str(output.relative_to(EVIDENCE)),
                     "representation": representation, "choice": choice}
        result = lock_selection(recipe, selection, artifacts)
        write_json(output / "completion.json", {"status": "selected", "utc": utc_now(),
                   "wall_seconds": time.monotonic() - started,
                   "process_cpu_seconds": time.process_time() - cpu_started,
                   "selection_sha256": file_hash(store.root / "selections" / f"{recipe}.json")}, exclusive=True)
        return result
    except BaseException as exc:
        write_json(output / "failure.json", {"status": "failed", "utc": utc_now(),
                   "error_type": type(exc).__name__, "error": str(exc),
                   "traceback": traceback.format_exc(), "wall_seconds": time.monotonic() - started,
                   "process_cpu_seconds": time.process_time() - cpu_started}, exclusive=True)
        raise


def compare(recipe):
    stage = EVIDENCE / "P1"
    barrier = json.loads((stage / "compare_open.json").read_text(encoding="utf-8"))
    path = stage / "selections" / f"{recipe}.json"
    if file_hash(path) != barrier["selection_sha256"][recipe]:
        raise ValueError("selection changed after barrier")
    value = json.loads(path.read_text(encoding="utf-8"))
    for artifact, digest in value["artifacts"].items():
        if file_hash(EVIDENCE / artifact) != digest:
            raise ValueError("selected artifact changed")
    choice = value["selection"]
    model_dir = EVIDENCE / choice["model_dir"]
    module = _module(recipe)
    if recipe in ("W1-R0", "W1-R1"):
        predictor = module.load_ridge(model_dir).predict_sequence
    elif recipe == "W1-LGB":
        predictor = module.load_lgb(model_dir).predict_sequence
    else:
        import torch
        from alpha_connectome.research_neural import configure_runtime
        configure_runtime("cuda:0")
        model = module.build_model(seed=17)
        state = torch.load(model_dir / choice["choice"]["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state"])
        model.to("cuda:0").eval()
        predictor = module.make_predictor(model, device="cuda:0")
    return evaluate(ResearchStore(), "compare", predictor,
                    EVIDENCE / choice["attempt_dir"] / "compare", choice["representation"])


def summary():
    results = {}
    stage = EVIDENCE / "P1"
    for recipe in RECIPES:
        path = stage / "selections" / f"{recipe}.json"
        if not path.exists():
            results[recipe] = {"status": "not_selected"}
            continue
        selected = json.loads(path.read_text(encoding="utf-8"))["selection"]
        comparison = EVIDENCE / selected["attempt_dir"] / "compare"
        results[recipe] = {"status": "selected", "choice": selected["choice"],
                           "compare_dir": str(comparison.relative_to(EVIDENCE))}
        if (comparison / "metrics.json").exists():
            results[recipe]["compare"] = json.loads((comparison / "metrics.json").read_text(encoding="utf-8"))
            results[recipe]["status"] = "compared"
    if all(value["status"] == "compared" for value in results.values()):
        control = EVIDENCE / results["W1-GRU"]["compare_dir"]
        for recipe, value in results.items():
            value["delta_wp_vs_gru"] = value["compare"]["wp"] - results["W1-GRU"]["compare"]["wp"]
            value["paired_vs_gru"] = paired_comparison(EVIDENCE / value["compare_dir"], control)
        write_json(stage / "summary.json", results, exclusive=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit", "open-compare", "compare", "status"))
    parser.add_argument("--recipe", choices=RECIPES)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action in ("fit", "compare") and args.recipe is None:
        parser.error("this action requires --recipe")
    if args.action == "prepare":
        result = prepare_research()
        result = {key: value for key, value in result.items() if key != "source_array_hashes"}
    elif args.action == "fit":
        result = fit(args.recipe, args.attempt)
    elif args.action == "open-compare":
        result = open_compare()
        # Single writer primes shared Compare cache before parallel evaluations.
        store = ResearchStore()
        for number, seq_ix in enumerate(store.ids("compare"), 1):
            for representation in ("X0", "X1"):
                store.get(seq_ix, representation)
            if number % 16 == 0:
                print(json.dumps({"cache_compare": number}), flush=True)
    elif args.action == "compare":
        result = compare(args.recipe)
    else:
        result = summary()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

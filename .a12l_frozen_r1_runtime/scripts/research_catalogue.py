"""Execute the fixed additional P1 families using the existing training core.

The original six recipes and their snapshots remain reproducible separately.
This coordinator shares their exact Fit/Tune data and scalers, but binds its
own recipes and closes its own Compare gate until every choice is locked.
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
import tomllib
import traceback

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
# Both native learners must precede PyArrow on this recorded Windows runtime.
import torch
import lightgbm  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alpha_connectome.research import (
    EVIDENCE, ResearchStore, canonical_hash, evaluate, file_hash, open_compare,
    paired_comparison, utc_now, versions, write_json,
)
from alpha_connectome.research_neural import _validate_explicit_recipe, state_sha256, train_neural
from research_wave import resource_snapshot

STAGE = EVIDENCE / "P1_extensions"
FAMILIES = {
    "F10-RFF256": "kernel", "W2-ESN128": "reservoir", "W2-LINRES128": "reservoir",
    "W2-KALMAN32": "kalman", "F11-GROUPS": "groups", "W2-DSSM": "ssm",
    "F07-ATTN128-W256-v1": "attention",
}
NEURAL = {"F11-GROUPS", "W2-DSSM", "F07-ATTN128-W256-v1"}


def module_for(recipe):
    return importlib.import_module("alpha_connectome.research_" + FAMILIES[recipe])


def spec_for(recipe, module):
    return module.LINEAR_CONTROL_SPEC if recipe == "W2-LINRES128" else module.SPEC


def source_paths(recipe):
    names = {"research.py", "research_ridge.py", "metric.py", "features.py", "paths.py", "data.py",
             f"research_{FAMILIES[recipe]}.py"}
    if recipe in NEURAL:
        names.update(("research_neural.py", "research_mlp.py"))
    return [Path(__file__).resolve(), ROOT / "scripts/research_wave.py",
            *[ROOT / "src/alpha_connectome" / name for name in sorted(names)]]


def snapshot_sources(paths, target):
    hashes = {}
    for source in paths:
        source = Path(source).resolve()
        relative = source.relative_to(ROOT)
        destination = Path(target) / relative
        digest = file_hash(source)
        if destination.exists():
            if file_hash(destination) != digest:
                raise ValueError(f"snapshot differs: {relative}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        hashes[relative.as_posix()] = digest
    return hashes


def prepare():
    STAGE.mkdir(parents=True, exist_ok=True)
    if (STAGE / "ready.json").exists():
        raise FileExistsError("catalogue already frozen; do not overwrite")
    base_root = EVIDENCE / "P1"
    base_protocol = json.loads((base_root / "protocol.json").read_text(encoding="utf-8"))
    base_ready = json.loads((base_root / "ready.json").read_text(encoding="utf-8"))
    if file_hash(base_root / "protocol.json") != base_ready["protocol_sha256"]:
        raise ValueError("source preprocessing protocol changed")
    if file_hash(ROOT / "src/alpha_connectome/research.py") != base_protocol["preprocessing_code_sha256"]:
        raise ValueError("P1 preprocessing source changed")
    with (ROOT / "configs/pilot_wave1.toml").open("rb") as stream:
        recipe = tomllib.load(stream)
    recipe["protocol"].update(id="pilot_catalogue_p1_v1", status="frozen", run_permission=True,
                              stage="P1_extensions", recipe_order=list(FAMILIES), seed=17)
    recipe["recipes"] = {}
    all_paths = set()
    for recipe_id in FAMILIES:
        module = module_for(recipe_id)
        paths = source_paths(recipe_id)
        all_paths.update(paths)
        entry = {"spec": spec_for(recipe_id, module),
                 "spec_sha256": canonical_hash(spec_for(recipe_id, module)),
                 "code_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths},
                 "representation": "X1" if recipe_id == "F10-RFF256" else "X0"}
        if recipe_id in NEURAL:
            model = module.build_model(seed=17)
            entry.update(model_module=type(model).__module__, model_class=type(model).__qualname__,
                         context_steps=model.context_steps,
                         model_source_sha256=file_hash(inspect.getfile(type(model))),
                         initial_state_sha256=state_sha256(model))
        recipe["recipes"][recipe_id] = entry
    for recipe_id in NEURAL:
        _validate_explicit_recipe(recipe, recipe_id, module_for(recipe_id).build_model(seed=17))
    write_json(STAGE / "recipes.json", recipe, exclusive=True)
    effective = deepcopy(base_protocol)
    effective.update(id="research_20261101/P1_extensions", frozen_utc=utc_now(),
                     source_recipe_sha256=file_hash(STAGE / "recipes.json"),
                     shared_preprocessing_protocol_sha256=base_ready["protocol_sha256"],
                     source_manifest_sha256=file_hash(ROOT / "configs/pilot_wave1_split.json"),
                     compare_barrier="six original and seven additional choices plus C0/C1 locked before first Compare")
    write_json(STAGE / "protocol.json", effective, exclusive=True)
    for name in ("scaler_X0.npz", "scaler_X1.npz", "weight_mean.npy"):
        if (STAGE / name).exists():
            raise FileExistsError(name)
        shutil.copy2(base_root / name, STAGE / name)
    ready = deepcopy(base_ready)
    ready.update(protocol_sha256=file_hash(STAGE / "protocol.json"),
                 source_preparation_sha256=file_hash(base_root / "ready.json"),
                 created_utc=utc_now(), preprocessing_refit=False)
    write_json(STAGE / "ready.json", ready, exclusive=True)
    hashes = snapshot_sources(sorted(all_paths), STAGE / "source_snapshot")
    write_json(STAGE / "source_snapshot/sha256.json", hashes, exclusive=True)
    return {"status": "frozen", "recipe_count": len(FAMILIES),
            "recipes_sha256": file_hash(STAGE / "recipes.json"), "shared_preprocessing": "P1"}


class CatalogueStore:
    def __init__(self):
        self.base = ResearchStore("P1")
        self.stage = "P1"  # data view: exact same Fit128/Tune64/Compare128
        self.root = STAGE
        self.protocol = json.loads((STAGE / "protocol.json").read_text(encoding="utf-8"))
        self.weight_mean = self.base.weight_mean
        self.scalers = self.base.scalers
        if self.protocol["memberships"] != self.base.protocol["memberships"]:
            raise ValueError("catalogue cannot silently change P1 membership")
        ready = json.loads((STAGE / "ready.json").read_text(encoding="utf-8"))
        if ready["protocol_sha256"] != file_hash(STAGE / "protocol.json"):
            raise ValueError("catalogue data binding changed")
        self._compare_ids = set(self.ids("compare"))

    def ids(self, role):
        return self.base.ids(role)

    def get(self, seq_ix, representation="X0"):
        if seq_ix in self._compare_ids and not (STAGE / "compare_open.json").exists():
            raise PermissionError("catalogue Compare is closed")
        return self.base.get(seq_ix, representation)

    def iter_sequences(self, role, representation="X0"):
        for seq_ix in self.ids(role):
            yield seq_ix, *self.get(seq_ix, representation)


def inner_binding(recipe_id, module, store, model_dir):
    representation = "X1" if recipe_id == "F10-RFF256" else "X0"
    paths = [Path(module.__file__).resolve(), ROOT / "src/alpha_connectome/research_ridge.py"]
    value = {"status": "frozen", "run_permission": True, "recipe_id": recipe_id,
             "spec_sha256": module.spec_sha256(), "protocol_sha256": file_hash(STAGE / "protocol.json"),
             "scaler_sha256": {representation: file_hash(STAGE / f"scaler_{representation}.npz")},
             "fit_weight_mean_sha256": file_hash(STAGE / "weight_mean.npy"),
             "code_sha256": {path.relative_to(ROOT).as_posix(): file_hash(path) for path in paths}}
    write_json(model_dir / "binding.json", value, exclusive=True)


def fit(recipe_id, attempt=1):
    if (STAGE / "compare_open.json").exists():
        raise PermissionError("catalogue choices already exposed to Compare")
    protocol = json.loads((STAGE / "recipes.json").read_text(encoding="utf-8"))
    entry = protocol["recipes"][recipe_id]
    for name, digest in entry["code_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"source changed after recipe freeze: {name}")
    store = CatalogueStore()
    if versions() != store.protocol["versions"]:
        raise ValueError("runtime differs from bound P1 runtime")
    module = module_for(recipe_id)
    preflight = resource_snapshot()
    if preflight["ram_available_bytes"] < 6 * 1024**3 or preflight["disk_free_bytes"] < 10 * 1024**3:
        raise RuntimeError("defer fit until resource headroom is available")
    directory = STAGE / recipe_id / f"attempt_{attempt:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    binding = {"status": "frozen", "run_permission": True, "recipe_id": recipe_id,
               "attempt": attempt, "created_utc": utc_now(), "code_sha256": entry["code_sha256"],
               "protocol_sha256": file_hash(STAGE / "protocol.json"),
               "recipe_file_sha256": file_hash(STAGE / "recipes.json"),
               "spec_sha256": entry["spec_sha256"]}
    write_json(directory / "binding.json", binding, exclusive=True)
    write_json(directory / "preflight.json", preflight, exclusive=True)
    started, cpu_started = time.monotonic(), time.process_time()
    model_dir = directory / "fit"
    try:
        if recipe_id in NEURAL:
            model = module.build_model(seed=17)
            def factory(fitted):
                predictor = module.make_predictor(fitted, device="cuda:0")
                first = store.ids("fit")[0]
                inputs, _, _ = store.get(first, "X0")
                full, _ = fitted.forward_chunk(torch.tensor(inputs[None], device="cuda:0"), None)
                expected = full[0].cpu().numpy()
                actual = predictor(inputs)
                atol = 2e-6 if recipe_id == "F11-GROUPS" else 2e-5
                rtol = 2e-5 if recipe_id == "F11-GROUPS" else 2e-4
                np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
                parity = {"fit_seq_ix": first, "rows": len(inputs), "atol": atol, "rtol": rtol,
                          "full_stream_max_abs_error": float(np.max(np.abs(actual - expected)))}
                if recipe_id == "W2-DSSM":
                    parity["synthetic_serial"] = module.check_synthetic_parity(fitted)
                identity = state_sha256(fitted)
                write_json(model_dir / f"parity_{identity}.json", parity, exclusive=True)
                return predictor
            choice = train_neural(store, recipe_id, model, model_dir, factory,
                                  device="cuda:0", protocol_path=(STAGE / "recipes.json").resolve())
            artifacts = [model_dir / "selected.json", model_dir / choice["checkpoint"]]
        else:
            model_dir.mkdir()
            if recipe_id in ("F10-RFF256", "W2-KALMAN32"):
                inner_binding(recipe_id, module, store, model_dir)
                function = module.fit_kernel if recipe_id == "F10-RFF256" else module.fit_kalman
                model = function(store, model_dir)
                artifacts = [model_dir / "weights.npz", model_dir / "manifest.json"]
            else:
                fitted = module.fit_reservoir(store, linear=recipe_id == "W2-LINRES128")
                model = fitted.model
                np.savez(model_dir / "weights.npz", **model.arrays())
                np.savez(model_dir / "moments.npz", **fitted.moments.arrays())
                np.savez(model_dir / "solution_float64.npz", coefficients=fitted.coefficients_float64,
                         intercept=fitted.intercept_float64)
                write_json(model_dir / "manifest.json", {"recipe_id": recipe_id,
                           "fit_seq_ix": list(fitted.fit_seq_ix), "spec": spec_for(recipe_id, module),
                           "weights_sha256": file_hash(model_dir / "weights.npz")}, exclusive=True)
                artifacts = [model_dir / "weights.npz", model_dir / "manifest.json"]
            scores = evaluate(store, "tune", model.predict_sequence, directory / "tune", entry["representation"])
            choice = {"rule": "single frozen closed-form recipe", "tune": scores}
        selection = {"recipe_id": recipe_id, "locked_utc": utc_now(), "choice": choice,
                     "attempt_dir": directory.relative_to(EVIDENCE).as_posix(),
                     "model_dir": model_dir.relative_to(EVIDENCE).as_posix(),
                     "representation": entry["representation"],
                     "artifacts": {path.relative_to(EVIDENCE).as_posix(): file_hash(path) for path in artifacts}}
        write_json(STAGE / "selections" / f"{recipe_id}.json", selection, exclusive=True)
        resources = {"status": "selected", "utc": utc_now(), "wall_seconds": time.monotonic() - started,
                     "process_cpu_seconds": time.process_time() - cpu_started}
        write_json(directory / "completion.json", resources, exclusive=True)
        return {"recipe_id": recipe_id, "tune": choice["tune"], "resources": resources}
    except BaseException as error:
        write_json(directory / "failure.json", {"status": "failed", "utc": utc_now(),
                   "error": str(error), "traceback": traceback.format_exc(),
                   "wall_seconds": time.monotonic() - started}, exclusive=True)
        raise


def open_catalogue_compare():
    hashes = {}
    for recipe_id in FAMILIES:
        path = STAGE / "selections" / f"{recipe_id}.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        for name, digest in value["artifacts"].items():
            if file_hash(EVIDENCE / name) != digest:
                raise ValueError("selected model artifact changed")
        hashes[recipe_id] = file_hash(path)
    write_json(STAGE / "compare_open.json", {"opened_utc": utc_now(), "selections": hashes}, exclusive=True)
    if not (EVIDENCE / "P1/compare_open.json").exists():
        open_compare()
    # One writer populates shared input caches before concurrent evaluations.
    store = CatalogueStore()
    for index, seq_ix in enumerate(store.ids("compare"), 1):
        for representation in ("X0", "X1"):
            store.get(seq_ix, representation)
        if index % 16 == 0:
            print(json.dumps({"compare_cache": index}), flush=True)
    return {"status": "compare_open", "catalogue_models": len(hashes)}


def compare(recipe_id):
    frozen = json.loads((STAGE / "recipes.json").read_text(encoding="utf-8"))
    for name, digest in frozen["recipes"][recipe_id]["code_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"source changed before Compare: {name}")
    gate = json.loads((STAGE / "compare_open.json").read_text(encoding="utf-8"))
    path = STAGE / "selections" / f"{recipe_id}.json"
    if file_hash(path) != gate["selections"][recipe_id]:
        raise ValueError("selection changed after opening Compare")
    selection = json.loads(path.read_text(encoding="utf-8"))
    for name, digest in selection["artifacts"].items():
        if file_hash(EVIDENCE / name) != digest:
            raise ValueError("selected weights changed")
    module = module_for(recipe_id)
    directory = EVIDENCE / selection["model_dir"]
    if recipe_id in NEURAL:
        from alpha_connectome.research_neural import configure_runtime
        configure_runtime("cuda:0")
        model = module.build_model(seed=17)
        checkpoint = torch.load(directory / selection["choice"]["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state"])
        model.to("cuda:0").eval()
        predictor = module.make_predictor(model, device="cuda:0")
    elif recipe_id == "F10-RFF256":
        predictor = module.load_kernel(directory).predict_sequence
    elif recipe_id == "W2-KALMAN32":
        predictor = module.load_kalman(directory).predict_sequence
    else:
        with np.load(directory / "weights.npz", allow_pickle=False) as arrays:
            predictor = module.ReservoirModel.from_arrays(arrays).predict_sequence
    return evaluate(CatalogueStore(), "compare", predictor,
                    EVIDENCE / selection["attempt_dir"] / "compare", selection["representation"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "fit", "open-compare", "compare"))
    parser.add_argument("--recipe", choices=list(FAMILIES))
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.action in ("fit", "compare") and args.recipe is None:
        parser.error("--recipe is required")
    if args.action == "prepare":
        result = prepare()
    elif args.action == "fit":
        result = fit(args.recipe, args.attempt)
    elif args.action == "open-compare":
        result = open_catalogue_compare()
    else:
        result = compare(args.recipe)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

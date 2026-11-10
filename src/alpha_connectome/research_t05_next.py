"""T05-next: separate, fail-closed stages over exact Selection122/Evaluation146.

No training of source models, U512 access, or resource registry of its own.
The candidate freeze can be inspected without opening external data. Execution
requires a final freeze, exact authorization and the coordinator's shared lease.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

import numpy as np

from .metric import GlobalWeightedPearson
from .research_t05 import canonical_hash, file_hash, transform_sequence

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FREEZE = ROOT / "configs/research_v2_t05_next_v1.freeze.candidate.json"
SOURCES = ("a16", "x1", "rolling")
ROLES = ("selection122", "evaluation146")
MOMENTS = ("weight", "mean_y", "mean_p", "yy", "pp", "yp")
STAGES = tuple(f"{role}_{source}" for role in ROLES for source in SOURCES) + ("select", "evaluate")
SHARED_REGISTRY = "artifacts/coordination/research_v2_queue_v3"
STAGE_WORKERS = {stage: f"T05_NEXT_{stage}" for stage in STAGES}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def owned(path):
    value = (ROOT / path).resolve()
    if not value.is_relative_to(ROOT):
        raise ValueError("path leaves current repository")
    return value


def write_json(path, value, *, replace=False):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if not replace:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)


def inspect(freeze_path=DEFAULT_FREEZE):
    """Hash local artifacts and prove memberships; no array values/data open."""
    freeze = read_json(freeze_path)
    for relative, expected in freeze["file_sha256"].items():
        if file_hash(owned(relative)) != expected:
            raise ValueError(f"binding changed: {relative}")
    split = read_json(owned(freeze["cohorts"]["manifest"]))
    base = read_json(owned(freeze["cohorts"]["a16_split"]))["memberships"]
    wave = read_json(owned(freeze["cohorts"]["t05_split"]))["memberships"]
    u512 = read_json(owned(freeze["cohorts"]["u512_manifest"]))["ordered_seq_ix"]
    excluded = set(base["base"] + base["meta"] + base["screen"] + u512)
    excluded.update(seq for role in ("fit", "tune", "compare", "confirm") for seq in wave[role])
    combined = []
    for role in ROLES:
        ids, groups = split["memberships"][role], split["row_groups"][role]
        contract = freeze["cohorts"][role]
        if (len(ids) != contract["count"] or len(ids) != len(set(ids))
                or len(ids) != len(groups) or len(set(groups)) != len(groups)
                or canonical_hash(ids) != contract["membership_sha256"]
                or canonical_hash(groups) != contract["row_groups_sha256"]
                or set(ids) & excluded):
            raise ValueError(f"ineligible cohort: {role}")
        combined.extend(ids)
    if len(combined) != len(set(combined)):
        raise ValueError("selection/evaluation overlap")
    if freeze["recipe"] != recipe():
        raise ValueError("unsupported scientific recipe")
    observed_versions = {"python": platform.python_version(), **{
        name: importlib.metadata.version(name) for name in freeze["versions"] if name != "python"}}
    if observed_versions != freeze["versions"]:
        raise ValueError("frozen library versions changed")
    return freeze, split


def recipe():
    return {
        "sources": list(SOURCES), "source_fit": False,
        "selection": "selection122", "evaluation": "evaluation146",
        "learned_pairs": ["a16+x1", "a16+rolling"],
        "alpha_grid": [i / 100 for i in range(101)],
        "formula": "float32((1-alpha)*clip(a16,-2,2)+alpha*clip(source,-2,2))",
        "selection_objective": "target-wise maximum pooled Global WP; exact ties smaller alpha",
        "selection_device": "cuda:0", "research_inference_device": "cuda:0",
        "controls": ["a16", "x1", "rolling", "average_x1", "average_rolling"],
        "fixed_average_alpha": [0.5, 0.5],
        "primary_gate": "optimized_rolling mean > a16 and optimized_x1; each target >= a16",
        "gate_scope": "signal for a separately frozen scaling proposal; no automatic fit or U512",
        "intervals": "paired whole sequences, 1000 bootstrap replicates, seed17, percentile95; descriptive",
        "development_reused": True, "independent_holdout": False, "post_evaluation_retune": False,
    }


def validate_stage_policy(freeze, policy, stage=None):
    """Check the exact T05 lane without acquiring a lease or importing models."""
    if stage is not None and stage not in STAGES:
        raise ValueError("unknown T05-next admission stage")
    admission = freeze["shared_admission"]
    if (policy.get("schema") != "parallel_stage_requests_v1" or policy.get("budget") != "open"
            or policy.get("no_future_stage_reservations") is not True):
        raise PermissionError("current-stage shared reservations without new caps are required")
    if (policy.get("registry_directory") != SHARED_REGISTRY
            or admission.get("registry_directory") != SHARED_REGISTRY):
        raise ValueError("T05-next must use the common registry")
    if admission.get("stage_workers") != STAGE_WORKERS:
        raise ValueError("exact T05-next stage worker mapping differs")
    if (set(policy.get("limits", {})) != {"lock_timeout_seconds", "health_poll_seconds"}
            or any(policy.get("scientific_permissions", {}).values())):
        raise ValueError("resource policy must not add caps or scientific permissions")
    expected_output = owned(freeze["output_root"])
    for current, worker_id in STAGE_WORKERS.items():
        worker = policy.get("workers", {}).get(worker_id, {})
        spec = worker.get("stages", {}).get(current, {})
        if (worker.get("task_id") != "T05_NEXT" or set(worker.get("stages", {})) != {current}
                or owned(worker.get("output_directory", ".")) != expected_output
                or policy.get("stage_workers", {}).get(current) != worker_id):
            raise ValueError(f"worker identity/output/stage mismatch: {current}")
        if spec.get("gpu") is not True or spec.get("kind") != ("learned_blend" if current == "select" else "inference"):
            raise ValueError(f"T05-next model stage must be GPU-only: {current}")
        request = spec.get("request", {})
        if (set(request) != {"cpu_threads", "ram_bytes", "vram_bytes", "disk_bytes"}
                or any(type(value) is not int or value <= 0 for value in request.values())
                or request["cpu_threads"] != worker.get("cpu_threads")):
            raise ValueError(f"invalid T05-next current-stage request: {current}")
    return {current: policy["workers"][worker_id]["stages"][current]
            for current, worker_id in STAGE_WORKERS.items()}


def validate_admission_contract(freeze, stage=None, *, require_enabled=False):
    """Resource-only review; never grants scientific execution authority."""
    admission = freeze["shared_admission"]
    if admission.get("status") != "PASS":
        raise PermissionError("shared admission is not reviewed")
    for key in ("policy", "review"):
        if file_hash(owned(admission[key])) != admission[key + "_sha256"]:
            raise ValueError("shared admission binding changed")
    policy = read_json(owned(admission["policy"]))
    validate_stage_policy(freeze, policy, stage)
    implementation = policy.get("implementation_path")
    if (implementation != "src/alpha_connectome/research_parallel.py"
            or policy.get("implementation_sha256") != file_hash(owned(implementation))
            or freeze["file_sha256"].get(implementation) != policy["implementation_sha256"]):
        raise ValueError("shared admission implementation binding changed")
    review = read_json(owned(admission["review"]))
    if review.get("verdict") not in ("PASS", "PASS_WITH_RISKS"):
        raise PermissionError("shared admission review failed")
    # Exact review linkage is checked here, not inferred from a filename.
    if review.get("policy_sha256") != admission["policy_sha256"]:
        raise ValueError("shared admission review is for another policy")
    enrolled = review.get("consumer_contracts", {}).get("T05_NEXT", {})
    if (review.get("schema") != "research_v2_stage_admission_review_v1"
            or review.get("policy_path") != admission["policy"]
            or review.get("implementation_sha256") != policy["implementation_sha256"]
            or review.get("grants_run_permission") is not False
            or enrolled.get("stages") != len(STAGES)
            or enrolled.get("policy_json_pointer") != "#/stage_workers"):
        raise ValueError("review does not bind the exact resource-only T05 contract")
    if require_enabled and (policy.get("execution_enabled") is not True
                            or not str(policy.get("validation_status", "")).startswith("passed")):
        raise PermissionError("reviewed resource admission is disabled")
    return policy


@contextmanager
def stage_lease(freeze, stage):
    """Only the reviewed common WorkerPool, with no private registry or models."""
    from .research_parallel import WorkerPool
    policy = validate_admission_contract(freeze, stage, require_enabled=True)
    pool = WorkerPool(owned(freeze["shared_admission"]["policy"]))
    if pool.policy != policy:
        raise ValueError("shared policy changed before admission")
    worker = STAGE_WORKERS[stage]
    with pool.acquire(worker, stage, cuda=True) as lease:
        yield lease, int(policy["workers"][worker]["cpu_threads"])


def authority(freeze_path, authorization_path, stage):
    if stage not in STAGES:
        raise ValueError("unknown T05-next stage")
    freeze = read_json(freeze_path)
    if freeze.get("status") != "FROZEN":
        raise PermissionError("candidate freeze does not authorize execution")
    auth = read_json(authorization_path)
    if (auth.get("status") != "authorized" or auth.get("freeze_sha256") != file_hash(freeze_path)
            or stage not in auth.get("stages", []) or not auth.get("user_command")):
        raise PermissionError("exact stage authorization missing")
    required = ("gpu_blend_selection",) if stage == "select" else (
        ("gpu_blend_inference", "evaluation_scoring") if stage == "evaluate"
        else ("external_train_exact_cohorts", "gpu_source_inference"))
    if any(auth.get("permissions", {}).get(name) is not True for name in required):
        raise PermissionError("stage permission missing")
    freeze, split = inspect(freeze_path)
    validate_admission_contract(freeze, stage, require_enabled=True)
    for relative, expected in freeze["execution_reviews_sha256"].items():
        path = owned(relative)
        if (file_hash(path) != expected
                or read_json(path).get("verdict") not in ("PASS", "PASS_WITH_RISKS")):
            raise PermissionError("execution review absent or changed")
    if not freeze["execution_reviews_sha256"]:
        raise PermissionError("execution reviews are absent")
    output = owned(freeze["output_root"])
    if not output.is_relative_to(ROOT / "artifacts/runs/research_v2/T05"):
        raise ValueError("output is not T05-owned")
    return freeze, split, auth, output


@contextmanager
def admitted(freeze, auth, output, stage, freeze_path):
    with stage_lease(freeze, stage) as (lease, threads):
        output.mkdir(parents=True, exist_ok=True)
        binding = {"freeze_sha256": file_hash(freeze_path), "authorization": auth,
                   "recipe_sha256": canonical_hash(recipe())}
        path = output / "binding.json"
        if path.exists():
            if read_json(path) != binding:
                raise ValueError("output binding changed")
        else:
            write_json(path, binding)
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = str(threads)
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        import lightgbm  # Windows DLL order, before torch/catboost/pyarrow.
        import torch
        import catboost
        del lightgbm, catboost
        if not torch.cuda.is_available():
            raise RuntimeError("GPU unavailable; release lease and return READY")
        if (torch.version.cuda != freeze["gpu_backend"]["cuda"]
                or list(torch.cuda.get_device_capability(0)) != freeze["gpu_backend"]["compute_capability"]
                or torch.cuda.get_device_name(0) != freeze["gpu_backend"]["device_name"]
                or torch.backends.cudnn.version() != freeze["gpu_backend"]["cudnn"]):
            raise ValueError("frozen CUDA backend changed")
        torch.set_num_threads(threads)
        snapshot = lease.check(force=True)
        with (output / "ledger.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"stage": stage, "event": "admitted", "resources": snapshot}) + "\n")
        try:
            yield lease, threads
        finally:
            # Each CLI call performs one stage and exits, releasing CUDA context.
            gc.collect()
            torch.cuda.empty_cache()
            with (output / "ledger.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"stage": stage, "event": "leaving_stage"}) + "\n")


def selection_seal(output):
    path = output / "selection.json"
    seal = read_json(output / "selection.seal.json")
    if file_hash(path) != seal["selection_sha256"]:
        raise ValueError("frozen selection changed")
    value = read_json(path)
    if value.get("recipe_sha256") != canonical_hash(recipe()):
        raise ValueError("selection recipe changed")
    for relative, digest in value["input_sha256"].items():
        if file_hash(output / relative) != digest:
            raise ValueError("selection input changed")
    return value


def infer(freeze, split, output, role, source, lease, threads):
    if role == "evaluation146":
        selection_seal(output)
    from .research_t01_refit_runner import AuthorizedReader
    from .research_t05_gpu import _load_models, _predict_pair
    from .research_t01_gpu import A16CudaPredictor
    ids = split["memberships"][role]
    destination = output / role
    destination.mkdir(exist_ok=True)
    complete = destination / f"{source}.complete.json"
    if complete.exists():
        raise FileExistsError("stage already sealed; no duplicate inference")
    prediction_path = destination / f"{source}.npy"
    # A partial stage is retained for explicit same-recipe recovery, never overwritten.
    if prediction_path.exists():
        raise FileExistsError("partial stage retained; recovery review required")
    reader = AuthorizedReader({**freeze["data"], "authorized_data_roles": [role]},
                              allowed_roles=(role,), heartbeat=lease.check)
    if reader.allowed != frozenset(ids):
        reader.close()
        raise ValueError("reader capability differs from current cohort")
    if [reader.groups[seq] for seq in ids] != split["row_groups"][role]:
        reader.close()
        raise ValueError("reader row-group mapping differs")
    maps = {}
    model = None
    try:
        maps[source] = np.lib.format.open_memmap(prediction_path, "w+", np.float32, (len(ids), 20000, 2))
        if source == "a16":
            for name, dtype, shape in (("targets", np.float32, (len(ids), 20000, 2)),
                                        ("mask", np.bool_, (len(ids), 20000))):
                path = destination / f"{name}.npy"
                if path.exists():
                    raise FileExistsError("unbound target/mask output")
                maps[name] = np.lib.format.open_memmap(path, "w+", dtype, shape)
            model = A16CudaPredictor(device="cuda:0")
        else:
            layout = "X1" if source == "x1" else "X1+ROLLING-EW"
            _, model = _load_models({"output_root": owned(freeze["t05_pilot_root"])}, layout)
        for position, seq in enumerate(ids):
            lease.check()
            raw, targets, mask = reader.read(seq)
            if source == "a16":
                prediction = model.predict(raw)
                maps["targets"][position], maps["mask"][position] = targets, mask
            else:
                features = transform_sequence(raw, layout)
                prediction = _predict_pair(model, features, threads, 65536)
                del features
            if prediction.shape != (20000, 2) or not np.isfinite(prediction).all():
                raise ValueError("invalid prediction")
            maps[source][position] = prediction
            for value in maps.values():
                value.flush()
        hashes = {name: file_hash(destination / f"{name}.npy") for name in maps}
        write_json(complete, {"source": source, "role": role, "device": "GPU",
                             "membership_sha256": canonical_hash(ids), "files_sha256": hashes,
                             "selection_sha256": file_hash(output / "selection.json") if role == "evaluation146" else None,
                             "freeze_sha256": read_json(output / "binding.json")["freeze_sha256"]})
    finally:
        reader.close()
        if source == "a16" and model is not None:
            model.close()
        del model
        for value in maps.values():
            value.flush()
            value._mmap.close()


@contextmanager
def arrays(output, role, split):
    opened, hashes = {}, {}
    try:
        for source in SOURCES:
            marker = output / role / f"{source}.complete.json"
            value = read_json(marker)
            if (value["membership_sha256"] != canonical_hash(split["memberships"][role])
                    or value["freeze_sha256"] != read_json(output / "binding.json")["freeze_sha256"]
                    or value["device"] != "GPU" or value["role"] != role or value["source"] != source
                    or set(value["files_sha256"]) != ({source, "targets", "mask"} if source == "a16" else {source})):
                raise ValueError("prediction alignment/provenance mismatch")
            if role == "evaluation146" and value["selection_sha256"] != file_hash(output / "selection.json"):
                raise ValueError("evaluation started under another selection")
            for name, expected in value["files_sha256"].items():
                relative = f"{role}/{name}.npy"
                path = output / relative
                if file_hash(path) != expected:
                    raise ValueError("prediction/target array SHA differs")
                hashes[relative] = expected
                opened[name] = np.load(path, mmap_mode="r", allow_pickle=False)
                shape = (len(split["memberships"][role]), 20000) + (() if name == "mask" else (2,))
                dtype = np.bool_ if name == "mask" else np.float32
                if opened[name].shape != shape or opened[name].dtype != dtype:
                    raise ValueError("prediction/target shape or dtype differs")
        if set(opened) != {*SOURCES, "targets", "mask"}:
            raise ValueError("incomplete cohort arrays")
        yield opened, hashes
    finally:
        for value in opened.values():
            value._mmap.close()


def gpu_blend(left, right, alpha):
    import torch
    if not left.is_cuda or not right.is_cuda:
        raise ValueError("blend inference must use CUDA")
    weight = torch.as_tensor(alpha, dtype=torch.float32, device=left.device)
    return ((1 - weight) * left.float().clamp(-2, 2) + weight * right.float().clamp(-2, 2)).clamp(-2, 2)


def select_weights(output, split, lease):
    import torch
    if (output / "selection.json").exists() or (output / "selection.seal.json").exists():
        raise FileExistsError("selection already exists; no duplicate blend fit")
    if (output / "evaluation146").exists():
        raise PermissionError("evaluation already opened before weight freeze")
    selected = {}
    with arrays(output, "selection122", split) as (saved, hashes):
        alpha = torch.as_tensor(recipe()["alpha_grid"], dtype=torch.float32, device="cuda:0")
        for source in ("x1", "rolling"):
            # Six sufficient statistics per grid point/target, merged globally.
            total = torch.zeros((6, 101, 2), dtype=torch.float64, device="cuda:0")
            for i in range(len(split["memberships"]["selection122"])):
                lease.check()
                mask = saved["mask"][i]
                y = torch.tensor(saved["targets"][i][mask], device="cuda:0").clamp(-2, 2).double()[:, None, :]
                a = torch.tensor(saved["a16"][i][mask], device="cuda:0")[:, None, :]
                b = torch.tensor(saved[source][i][mask], device="cuda:0")[:, None, :]
                p = gpu_blend(a, b, alpha[None, :, None]).double()
                w = y.abs()
                total[0] += w.sum(0)
                total[1] += (w * y).sum(0)
                total[2] += (w * y * y).sum(0)
                total[3] += (w * p).sum(0)
                total[4] += (w * p * p).sum(0)
                total[5] += (w * y * p).sum(0)
            sw, sy, syy, sp, spp, syp = total
            vy, vp = syy - sy.square() / sw, spp - sp.square() / sw
            if not bool(((sw >= 1e-8) & (vy / sw > 1e-16) & (vp / sw > 1e-16)).all()):
                raise ValueError("undefined selection grid metric")
            scores = ((syp - sy * sp / sw) / torch.sqrt(vy * vp)).clamp(-1, 1)
            if not bool(torch.isfinite(scores).all()):
                raise ValueError("nonfinite selection scores")
            chosen = torch.argmax(scores, dim=0)
            selected[source] = alpha[chosen].cpu().tolist()
            replay = GlobalWeightedPearson()
            for i in range(len(split["memberships"]["selection122"])):
                lease.check()
                a = torch.tensor(np.asarray(saved["a16"][i]), device="cuda:0")
                b = torch.tensor(np.asarray(saved[source][i]), device="cuda:0")
                replay.update(saved["targets"][i], gpu_blend(a, b, selected[source]).cpu().numpy(), saved["mask"][i])
            result = replay.result()
            selected_scores = scores[chosen, torch.arange(2, device="cuda:0")].cpu().numpy()
            if result["undefined_targets"] or not np.allclose(
                    selected_scores, [result["wp_t0"], result["wp_t1"]], rtol=0, atol=1e-10):
                raise ValueError("GPU selection differs from canonical float32 replay")
        write_json(output / "selection.json", {"recipe_sha256": canonical_hash(recipe()),
                    "input_sha256": hashes, "weights": selected, "device": "cuda:0",
                    "evaluation_opened": False})
        write_json(output / "selection.seal.json", {"selection_sha256": file_hash(output / "selection.json")})


def gate(metrics):
    candidate, control, matched = (metrics[name] for name in ("optimized_rolling", "a16", "optimized_x1"))
    return (candidate["wp"] > control["wp"] and candidate["wp"] > matched["wp"]
            and all(candidate[key] >= control[key] for key in ("wp_t0", "wp_t1")))


def evaluate(output, split, lease):
    import torch
    from .research import bootstrap_scores
    from .research_t05_runner import _ErrorDiversity
    selection = selection_seal(output)
    names = (*SOURCES, "average_x1", "average_rolling", "optimized_x1", "optimized_rolling")
    ids = split["memberships"]["evaluation146"]
    metrics = {name: GlobalWeightedPearson() for name in names}
    moments = {name: np.empty((len(ids), 6, 2), np.float64) for name in names}
    diversity = {source: _ErrorDiversity() for source in ("x1", "rolling")}
    destination = output / "evaluation"
    destination.mkdir(exist_ok=False)
    predictions = {name: np.lib.format.open_memmap(destination / f"{name}.npy", "w+", np.float32,
                   (len(ids), 20000, 2)) for name in names[3:]}
    try:
        with arrays(output, "evaluation146", split) as (saved, hashes):
            for i in range(len(ids)):
                lease.check()
                y, mask = saved["targets"][i], saved["mask"][i]
                values = {source: np.asarray(saved[source][i]) for source in SOURCES}
                control = torch.tensor(values["a16"], device="cuda:0")
                for source in ("x1", "rolling"):
                    right = torch.tensor(values[source], device="cuda:0")
                    diversity[source].update(y, values[source], values["a16"], mask)
                    for prefix, weight in (("average", [0.5, 0.5]), ("optimized", selection["weights"][source])):
                        name = f"{prefix}_{source}"
                        values[name] = gpu_blend(control, right, weight).cpu().numpy()
                        predictions[name][i] = values[name]
                for name in names:
                    metrics[name].update(y, values[name], mask)
                    one = GlobalWeightedPearson()
                    one.update(y, values[name], mask)
                    moments[name][i] = np.stack([getattr(one, key) for key in MOMENTS])
        results = {name: metric.result() for name, metric in metrics.items()}
        if any(v["undefined_targets"] or v["rows"] != len(ids) * 19901 for v in results.values()):
            raise ValueError("undefined evaluation metric or mask mismatch")
        np.savez(destination / "moments.npz", seq_ix=np.asarray(ids, np.int64), **moments)
        for value in predictions.values():
            value.flush()
        # Durable inference outputs exist; bootstrap and hashes need no GPU.
        del control, right
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        lease.yield_gpu(quiesced=True)
        torch.set_num_threads(1)
        lease.resize(cpu_threads=1)
        index = np.random.default_rng(17).integers(0, len(ids), size=(1000, len(ids)))
        samples = {name: bootstrap_scores(value, index) for name, value in moments.items()}
        intervals = {}
        for control_name in ("a16", "optimized_x1", "average_rolling"):
            delta = samples["optimized_rolling"] - samples[control_name]
            intervals[control_name] = {"t0_t1": np.quantile(delta, [.025, .975], axis=0).tolist(),
                                      "mean": np.quantile(delta.mean(1), [.025, .975]).tolist()}
        outputs = {name: file_hash(destination / f"{name}.npy") for name in predictions}
        outputs["moments"] = file_hash(destination / "moments.npz")
        write_json(output / "result.json", {"status": "COMPLETE", "metrics": results,
                   "membership_sha256": canonical_hash(ids), "input_sha256": hashes,
                   "selection_sha256": file_hash(output / "selection.json"), "outputs_sha256": outputs,
                   "freeze_sha256": read_json(output / "binding.json")["freeze_sha256"],
                   "error_diversity_vs_a16": {k: v.result() for k, v in diversity.items()},
                   "paired_ci95": intervals, "gate_pass": gate(results),
                   "development_reused": True, "independent_holdout_claim": False,
                   "u512_opened": False, "scaling_authorized": False})
    finally:
        for value in predictions.values():
            value.flush()
            value._mmap.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "inspect-admission", *STAGES))
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--authorization", type=Path)
    args = parser.parse_args(argv)
    if args.stage in ("inspect", "inspect-admission"):
        freeze, _ = inspect(args.freeze)
        result = {"status": freeze["status"], "checked_files": len(freeze["file_sha256"]),
                  "freeze_sha256": file_hash(args.freeze), "external_data_read": False}
        if args.stage == "inspect-admission":
            policy = validate_admission_contract(freeze)
            result.update(admission_contract="PASS", registered_stages=list(STAGES),
                          resource_policy_enabled=policy["execution_enabled"],
                          scientific_run_authorized=False, lease_acquired=False)
        print(json.dumps(result))
        return
    if args.authorization is None:
        raise PermissionError("--authorization is required")
    freeze, split, auth, output = authority(args.freeze, args.authorization, args.stage)
    with admitted(freeze, auth, output, args.stage, args.freeze) as (lease, threads):
        if args.stage == "select":
            select_weights(output, split, lease)
        elif args.stage == "evaluate":
            evaluate(output, split, lease)
        else:
            role, source = args.stage.rsplit("_", 1)
            infer(freeze, split, output, role, source, lease, threads)


if __name__ == "__main__":
    main()

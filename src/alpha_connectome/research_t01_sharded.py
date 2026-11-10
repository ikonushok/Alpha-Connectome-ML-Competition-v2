"""T01 r3: bounded LightGBM shard fits, using the existing MG14 workflow."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path

import numpy as np
import torch

from . import research_t01_refit_runner as base
from .research_gpu_trees import CudaLightGBMRegressor
from .research_parallel import WorkerPool


FREEZE = base.ROOT / "configs/research_v2_t01_refit_v3.freeze.json"
CONTINUATION_REVIEW = base.ROOT / "configs/research_v2_t01_refit_v3.post_t168.review.json"
EVIDENCE = base.EVIDENCE / "r3_sharded"
CACHE = base.EVIDENCE / "t168"
FEATURES = CACHE / "frozen_features.json"
ROWS_PER_SEQ = base.SEQUENCE_LENGTH - base.WARMUP
SHARDS = 8
TREES = 300
INFERENCE_BATCH = 2048
FIT_PARAMS = {
    "objective": "regression", "learning_rate": 0.05, "num_leaves": 31,
    "max_depth": 8, "min_data_in_leaf": 100, "max_bin": 63,
    "bagging_fraction": 1.0, "bagging_freq": 0, "feature_fraction": 1.0,
    "device_type": "gpu", "num_threads": 4, "seed": 17, "data_random_seed": 17,
    "feature_fraction_seed": 17, "bagging_seed": 17, "verbosity": 1,
    "gpu_platform_id": 0, "gpu_device_id": 0, "gpu_use_dp": True,
}


def shard_bounds(count):
    return [(i * count // SHARDS, (i + 1) * count // SHARDS) for i in range(SHARDS)]


def stage_plan():
    shards = [
        {"id": f"t168_s{shard:02d}_t{target}", "request": "t168_fit", "shard": shard, "target": target}
        for shard in range(SHARDS) for target in (0, 1)
    ]
    # The r2 cache is a read-only parent. All other checkpoints have a new root.
    downstream = [stage for stage in base.stage_plan()[4:] if stage["id"] != "neural_cleanup"]
    return shards + downstream + [{"id": "u512", "request": "prediction", "role": "u512"}]


def model_path(shard, target):
    return EVIDENCE / "t168" / f"s{shard:02d}.t{target}.txt"


def opencl_capacity():
    """Read the frozen platform/device allocation limits, without model work."""
    cl = ctypes.WinDLL("OpenCL.dll")
    size = ctypes.c_size_t
    ptr = ctypes.c_void_p
    uint = ctypes.c_uint
    cl.clGetPlatformIDs.argtypes = [uint, ctypes.POINTER(ptr), ctypes.POINTER(uint)]
    cl.clGetDeviceIDs.argtypes = [ptr, ctypes.c_uint64, uint, ctypes.POINTER(ptr), ctypes.POINTER(uint)]
    cl.clGetDeviceInfo.argtypes = [ptr, uint, size, ptr, ctypes.POINTER(size)]

    def check(code):
        if code:
            raise RuntimeError(f"OpenCL device preflight failed: {code}")

    platform, device = ptr(), ptr()
    check(cl.clGetPlatformIDs(1, ctypes.byref(platform), None))
    check(cl.clGetDeviceIDs(platform, 0xFFFFFFFF, 1, ctypes.byref(device), None))
    name = ctypes.create_string_buffer(256)
    check(cl.clGetDeviceInfo(device, 0x102B, len(name), name, None))
    capacity = {}
    for key, field in (("max_allocation_bytes", 0x1010), ("global_bytes", 0x101F)):
        value = ctypes.c_uint64()
        check(cl.clGetDeviceInfo(device, field, ctypes.sizeof(value), ctypes.byref(value), None))
        capacity[key] = value.value
    return {"device": name.value.decode(), **capacity}


class ShardedForest:
    """Equal CUDA float64 mean per target, in frozen shard order."""

    def __init__(self, models):
        self.models = models

    @classmethod
    def from_checkpoints(cls):
        return cls(tuple(tuple(CudaLightGBMRegressor.from_file(model_path(shard, target))
                               for shard in range(SHARDS)) for target in (0, 1)))

    def predict_tensor(self, values):
        x = torch.as_tensor(values, dtype=torch.float64, device="cuda")
        batches = []
        for batch in x.split(INFERENCE_BATCH):
            outputs = []
            for models in self.models:
                total = models[0].predict_tensor(batch)
                for model in models[1:]:
                    total.add_(model.predict_tensor(batch))
                outputs.append(total.div_(SHARDS))
            batches.append(torch.stack(outputs, dim=1))
        prediction = torch.cat(batches)
        if not torch.isfinite(prediction).all():
            raise FloatingPointError("nonfinite sharded T168 prediction")
        return prediction.to(torch.float32)


def _validate_membership(freeze, split):
    roles = split["memberships"]
    fit = roles["fit8485"]
    universal = base._read(base.ROOT / "configs/universal_compare_u512.json")
    if len(fit) != 8485 or len(set(fit)) != len(fit):
        raise ValueError("Fit8485 membership changed")
    if len(roles["u512"]) != 512 or len(set(roles["u512"])) != 512 or roles["u512"] != universal["ordered_seq_ix"]:
        raise ValueError("exact ordered U512 changed")
    if any(set(roles["u512"]) & set(roles[role])
           for role in ("fit8485", "fit8192", "selection122", "evaluation146")):
        raise ValueError("Fit or development membership intersects U512")
    expected = [[start, stop] for start, stop in shard_bounds(len(fit))]
    if freeze["shard_bounds"] != expected or freeze["stages"] != stage_plan():
        raise ValueError("shard membership or stage order differs from implementation")


def _verify_files(files, heartbeat=None):
    for relative, digest in files.items():
        if base._sha(base.ROOT / relative, heartbeat) != digest:
            raise PermissionError(f"frozen SHA changed: {relative}")


def _completed_forest(freeze, review):
    """Replace the raw-cache dependency only after all frozen model seals verify."""
    seal_path = EVIDENCE / "t168.complete.json"
    seal = base._read(seal_path)
    freeze_sha = base._sha(FREEZE)
    if (base._sha(seal_path) != review["forest_seal_sha256"]
            or seal["status"] != "T168_COMPLETE" or seal["freeze_sha256"] != freeze_sha
            or seal["split_sha256"] != freeze["split_sha256"] or seal["all_stage_leases_closed"] is not True):
        raise PermissionError("completed T168 forest seal is invalid")
    stages = [stage for stage in freeze["stages"] if stage["request"] == "t168_fit"]
    for stage, entry in zip(stages, seal["models"], strict=True):
        stage_id = stage["id"]
        model = model_path(stage["shard"], stage["target"]).relative_to(base.ROOT).as_posix()
        receipt = EVIDENCE / "stages" / f"{stage_id}.complete.json"
        saved = base._read(receipt)
        if (entry["stage"] != stage_id or entry["model"] != model
                or entry["trees"] != freeze["trees_per_shard_target"]
                or base._sha(receipt) != entry["checkpoint_sha256"]
                or saved["stage"] != stage or saved["freeze_sha256"] != freeze_sha
                or saved["files_sha256"] != {model: entry["sha256"]}):
            raise PermissionError(f"T168 model provenance changed: {stage_id}")
        _verify_files(saved["files_sha256"])


def inspect():
    freeze = base._read(FREEZE)
    if freeze["status"] != "FROZEN_AWAITING_RUN_PERMISSION":
        raise PermissionError("r3 recipe is not frozen")
    files = dict(freeze["sha256"])
    continuation = CONTINUATION_REVIEW.exists()
    if continuation:
        review = base._read(CONTINUATION_REVIEW)
        source = Path(__file__).resolve().relative_to(base.ROOT).as_posix()
        transfer = review["source_transfer"]
        snapshot = EVIDENCE / "dispatch/t168_fit_runner.source.txt"
        if (review["verdict"] != "PASS" or review["freeze_sha256"] != base._sha(FREEZE)
                or transfer["path"] != source or transfer["previous_sha256"] != files[source]
                or base._sha(snapshot) != files[source]):
            raise PermissionError("post-T168 source transfer is invalid")
        files[source] = transfer["current_sha256"]
    _verify_files(files)
    split = base._read(base.SPLIT)
    _validate_membership(freeze, split)
    if freeze["fit_params"] != FIT_PARAMS or freeze["trees_per_shard_target"] != TREES:
        raise ValueError("shard fit differs from the frozen recipe")
    if continuation:
        _completed_forest(freeze, review)
        manifest = base._read(CACHE / "ready.json")
    else:
        manifest = base._verify_cache(CACHE)
    if manifest["seq_ix"] != split["memberships"]["fit8485"]:
        raise ValueError("sealed T168 cache order differs from Fit8485")
    return freeze


def preflight():
    """Atomic admission and synthetic fit/inference for the first frozen shard."""
    import lightgbm as lgb

    freeze = inspect()
    stage = _next(freeze)
    if stage is None or stage["request"] != "t168_fit":
        raise ValueError("use a stage-specific preflight after the shard fits")
    pool = WorkerPool(base.ROOT / freeze["policy"])
    worker = freeze["workers"]["t168_fit"]
    request = freeze["t168_stage_request"]
    capacity = opencl_capacity()
    bounds = freeze["opencl_resource_estimate"]
    if (capacity["device"] != freeze["device_policy"]["device_name"]
            or bounds["feature_buffer_bytes"] > capacity["max_allocation_bytes"]
            or bounds["estimated_gpu_bytes"] > request["vram_bytes"]):
        raise MemoryError("physical OpenCL allocation or WorkerPool request is insufficient")
    with pool.acquire(worker, "t168_fit", cuda=True, stage_request=request) as lease:
        base._require_t168_gpu_runtime(freeze)
        backend = base._configure_backend(freeze)
        torch.set_num_threads(request["cpu_threads"])
        before = lease.health_snapshot()
        rng = np.random.default_rng(17)
        x = rng.normal(size=(4096, 168)).astype(np.float32)
        y = x[:, 0].copy()
        dataset = lgb.Dataset(x, label=y, params=FIT_PARAMS).construct()
        if base._t168_opencl_minimum_bytes(dataset)[0] <= 0:
            raise RuntimeError("OpenCL preallocation probe failed")
        model = lgb.train(FIT_PARAMS, dataset, num_boost_round=1)
        gpu = CudaLightGBMRegressor(model)
        output = ShardedForest(((gpu,) * SHARDS, (gpu,) * SHARDS)).predict_tensor(x)
        if not output.is_cuda or output.shape != (len(x), 2) or not torch.equal(output[:, 0], output[:, 1]):
            raise RuntimeError("sharded CUDA inference smoke failed")
        del output, gpu, model, dataset
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        after = lease.health_snapshot()
    return {
        "verdict": "PASS", "stage": stage["id"], "freeze_sha256": base._sha(FREEZE),
        "lease": lease.token, "released": lease.closed, "capacity": capacity, "backend": backend,
        "stage_request": request, "host_reserve": pool.policy["host_reserve"],
        "before": {key: before[key] for key in ("logical_cpus", "ram_available_bytes", "disk_free_bytes", "gpu_free_bytes")},
        "after_gpu_free_bytes": after["gpu_free_bytes"],
        "synthetic_fit_trees": 1, "synthetic_cuda_inference_rows": len(x),
        "full_scale_fit_verified": False, "training_permission": False,
    }


def _fit(stage, lease, freeze):
    import lightgbm as lgb

    shard, target = stage["shard"], stage["target"]
    base._verify_cache(CACHE)
    start, stop = freeze["shard_bounds"][shard]
    rows = slice(start * ROWS_PER_SEQ, stop * ROWS_PER_SEQ)
    x = np.load(CACHE / "x.npy", mmap_mode="r", allow_pickle=False)[rows]
    y = np.ascontiguousarray(np.load(CACHE / "y.npy", mmap_mode="r", allow_pickle=False)[rows, target])
    weights = np.abs(y.astype(np.float64))
    mean = weights.mean()
    if not math.isfinite(mean) or mean <= 0:
        raise ValueError("undefined shard target weight mean")
    weights = (weights / mean).astype(np.float32)
    data = lgb.Dataset(x, label=y, weight=weights, params=FIT_PARAMS,
                       feature_name=base._read(FEATURES)["schemas"]["F0_T"]).construct()
    required, _ = base._t168_opencl_minimum_bytes(data)
    capacity = opencl_capacity()
    if required > lease.entry["vram_limit"] or len(x) * x.shape[1] > capacity["max_allocation_bytes"]:
        raise MemoryError("T168 shard exceeds bound GPU reservation or OpenCL single allocation")

    def check(_):
        health = lease.check()
        if health["gpu_free_bytes"] < lease.pool.policy["host_reserve"]["vram_bytes"]:
            raise MemoryError("shared GPU reserve depleted during T168")

    check(None)
    model = lgb.train(FIT_PARAMS, data, num_boost_round=TREES, callbacks=[check])
    if model.num_trees() != TREES:
        raise RuntimeError("shard fit did not produce the frozen number of trees")
    path = model_path(shard, target)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    base._verify_cache(CACHE)
    temporary = path.with_suffix(".txt.partial")
    model.save_model(str(temporary))
    temporary.replace(path)
    return [path]


def _u512(freeze, auth, lease):
    result = base._read(EVIDENCE / "result.json")
    if result["status"] != "EVALUATION_COMPLETE_PENDING_SEPARATE_U512":
        raise PermissionError("Evaluation146 did not open U512")
    control = freeze["comparison_binding"]
    if base._sha(base.ROOT / control["prediction_path"], lease.check) != control["control_prediction_sha256"]:
        raise ValueError("exact A16 control predictions changed")
    reference = np.load(base.ROOT / control["prediction_path"], mmap_mode="r", allow_pickle=False)
    if reference.shape != (512, base.SEQUENCE_LENGTH, 2) or reference.dtype != np.float32:
        raise ValueError("invalid exact A16 control shape or dtype")
    ids = base._read(base.SPLIT)["memberships"]["u512"]
    scalers = base._scalers(evidence=EVIDENCE)
    models, forest = base._prediction_models(evidence=EVIDENCE, forest_factory=ShardedForest.from_checkpoints)
    predictions = EVIDENCE / "predictions"
    reader = base.AuthorizedReader(auth, allowed_roles=["u512"], heartbeat=lease.check)
    try:
        base._predict_all(reader, {"u512": ids}, scalers[0][:2], scalers[1][:2], models, forest,
                          base._read(FEATURES), predictions, control_predictions=reference)
    finally:
        reader.close()
    base._verify_prediction_role("u512", ids, lease.check, evidence=EVIDENCE)
    alpha = base._read(EVIDENCE / "selection.freeze.json")["selected_alpha"]
    comparison = base._select_and_score({"u512": ids}, predictions, selected_alpha=alpha,
                                        save_blends=True, heartbeat=lease.check)
    actual = comparison["roles"]["u512"]["A16"]
    for metric, key in (("wp", "control_exact_mean"), ("wp_t0", "control_exact_t0"), ("wp_t1", "control_exact_t1")):
        if abs(actual[metric] - control[key]) > 1e-12:
            raise ValueError(f"exact A16 control metric mismatch: {metric}")
    if actual["rows"] != 10_189_312:
        raise ValueError("exact U512 mask count changed")
    output = EVIDENCE / "u512.result.json"
    base._write(output, {
        **comparison, "freeze_sha256": base._sha(FREEZE), "control_binding": control,
        "development_reused": True, "independent_holdout_claim": False,
    }, exclusive=True)
    return [output, predictions / "u512.json", predictions / "u512.blend.npy"]


def _next(freeze):
    for stage in freeze["stages"]:
        receipt = EVIDENCE / "stages" / f"{stage['id']}.complete.json"
        if not receipt.exists():
            return stage
        seal = base._read(receipt)
        if seal["stage"] != stage or seal["freeze_sha256"] != base._sha(FREEZE):
            raise PermissionError("completed stage belongs to a different freeze")
        _verify_files(seal["files_sha256"])
    return None


def run(stage_id, authorization_path):
    freeze = inspect()
    stage = _next(freeze)
    if stage is None or stage["id"] != stage_id:
        raise PermissionError("only the next incomplete frozen r3 stage is reachable")
    auth = base._read(authorization_path)
    if (auth.get("schema") != "research_v2_t01_refit_v3_stage_authorization_v1"
            or auth.get("run_permission") is not True or auth.get("freeze_sha256") != base._sha(FREEZE)
            or auth.get("authorized_stage_ids") != [stage_id]):
        raise PermissionError("missing separate r3 stage authorization")
    if CONTINUATION_REVIEW.exists():
        if (stage["request"] == "t168_fit"
                or auth.get("continuation_review_sha256") != base._sha(CONTINUATION_REVIEW)):
            raise PermissionError("authorization must bind the reviewed post-T168 continuation")
    for key in ("review", "preflight"):
        path = base.ROOT / auth[key]
        proof = base._read(path)
        if (base._sha(path) != auth[key + "_sha256"] or proof["freeze_sha256"] != auth["freeze_sha256"]
                or proof["verdict"] != "PASS"):
            raise PermissionError(f"r3 {key} is missing or bound to another recipe")
    if base._read(base.ROOT / auth["preflight"])["stage"] != stage_id:
        raise PermissionError("r3 preflight is for a different stage")
    base._authorize_stage(auth, stage)
    if stage.get("role") == "u512" and auth.get("u512_permission") is not True:
        raise PermissionError("U512 requires separate explicit permission")
    pool = WorkerPool(base.ROOT / freeze["policy"])
    worker, request = freeze["workers"][stage["request"]], stage["request"]
    spec = pool.policy["workers"][worker]["stages"][request]
    smaller = freeze["t168_stage_request"] if request == "t168_fit" else None
    with pool.acquire(worker, request, cuda=spec["gpu"], stage_request=smaller) as lease:
        torch.set_num_threads(lease.entry["cpu_threads"])
        if spec["gpu"]:
            base._configure_backend(freeze)
        if request == "t168_fit":
            base._require_t168_gpu_runtime(freeze)
        started = EVIDENCE / "stages" / f"{stage_id}.started.json"
        base._write(started, {"stage": stage, "lease": lease.token,
                              "authorization_sha256": base._sha(authorization_path)}, exclusive=True)
        base._ledger("stage_started", evidence=EVIDENCE, stage=stage_id, lease=lease.token)
        try:
            if request == "t168_fit":
                outputs = _fit(stage, lease, freeze)
            elif stage_id == "u512":
                outputs = _u512(freeze, auth, lease)
            else:
                outputs = base._execute_stage(stage, auth, lease, evidence=EVIDENCE, freeze_path=FREEZE,
                                              forest_factory=ShardedForest.from_checkpoints, feature_path=FEATURES,
                                              control_artifact_sha256=freeze["development_control_sha256"])
            seal = {"stage": stage, "freeze_sha256": base._sha(FREEZE), "lease": lease.token,
                    "files_sha256": {p.relative_to(base.ROOT).as_posix(): base._sha(p, lease.check) for p in outputs}}
            base._write(started.with_name(f"{stage_id}.complete.json"), seal, exclusive=True)
            base._ledger("durable_checkpoint", evidence=EVIDENCE, stage=stage_id, lease=lease.token)
        except Exception as error:
            base._ledger("stage_failed", evidence=EVIDENCE, stage=stage_id, error=f"{type(error).__name__}: {error}")
            raise
        finally:
            if spec["gpu"]:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
    base._ledger("resources_released", evidence=EVIDENCE, stage=stage_id, lease=lease.token)
    return seal

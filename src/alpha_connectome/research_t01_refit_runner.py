"""Fail-closed execution helpers for the frozen T01-R recipe.

No external path is resolved until an authorization document binds the exact
freeze SHA and explicitly grants data access plus fit.  The coordinator keeps
durable checkpoints and predictions; scratch deletion is manifest-only.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .features import FEATURE_NAMES, TARGET_NAMES
from .research_t01_legacy import (
    LegacyGRU, LegacyMinGRU, SEQUENCE_LENGTH, T168, WARMUP, mg14_dag_cuda,
    select_t168_structure, weighted_mse,
)

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / "configs/research_v2_t01_refit_v2.freeze.json"
SPLIT = ROOT / "configs/research_v2_t01_refit_v1.split.candidate.json"
AUTHORIZATION = ROOT / "configs/research_v2_t01_refit_v2.stages.authorization.json"
EVIDENCE = ROOT / "artifacts/runs/research_v2/T01/refit_v2"


def _read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def _sha(path, heartbeat=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
            if heartbeat is not None: heartbeat()
    return digest.hexdigest()


def _write(path, value, *, exclusive=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists(): raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def resource_snapshot(path: Path | None = None):
    """Best-effort multi-source telemetry; no single failed API hides others."""
    import ctypes
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    ("total_physical", ctypes.c_ulonglong), ("available_physical", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong), ("available_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended", ctypes.c_ulonglong)]
    memory = MemoryStatus(); memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("GlobalMemoryStatusEx failed")
    disk = shutil.disk_usage(ROOT)
    result = {"unix": time.time(), "cpu_logical": os.cpu_count(), "cpu_percent": None,
              "ram_total_bytes": memory.total_physical,
              "ram_available_bytes": memory.available_physical, "disk_total_bytes": disk.total,
              "disk_free_bytes": disk.free, "gpu": None, "warnings": []}
    try:
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            result["gpu"] = {"name": torch.cuda.get_device_name(), "vram_free_bytes": free,
                             "vram_total_bytes": total}
        else: result["warnings"].append("torch.cuda unavailable")
    except Exception as error: result["warnings"].append(f"CUDA telemetry: {type(error).__name__}: {error}")
    if path is not None: _write(path, result)
    return result


def _admit(snapshot, *, disk_bytes=0, gpu=False):
    if snapshot["ram_available_bytes"] < 8 * 2**30: raise MemoryError("stage needs 8GiB available RAM")
    if snapshot["disk_free_bytes"] - disk_bytes < 4 * 2**30: raise OSError("stage would leave under authorized 4GiB disk guard")
    if gpu and (not snapshot["gpu"] or snapshot["gpu"]["vram_free_bytes"] < 4 * 2**30):
        raise MemoryError("stage needs CUDA and 4GiB free VRAM")


def inspect_authorization(path: Path = AUTHORIZATION):
    """Metadata only. It never resolves paths.local or opens Parquet."""
    if not path.is_file():
        raise PermissionError("separate frozen-recipe authorization is absent")
    auth, freeze, split = _read(path), _read(FREEZE), _read(SPLIT)
    required = {"schema": "research_v2_t01_refit_stages_authorization_v1", "run_permission": True}
    if any(auth.get(k) != v for k, v in required.items()): raise PermissionError("authorization flags incomplete")
    if auth.get("freeze_sha256") != _sha(FREEZE) or auth.get("split_sha256") != _sha(SPLIT):
        raise PermissionError("authorization does not bind current freeze/split")
    if freeze.get("status") != "FROZEN_AWAITING_RUN_PERMISSION": raise ValueError("recipe is not frozen")
    amendment_path = ROOT / auth["source_amendment"]
    if _sha(amendment_path) != auth["source_amendment_sha256"]:
        raise PermissionError("source amendment changed")
    amendment = _read(amendment_path)
    if auth.get("t168_recovery") != amendment.get("t168_recovery"):
        raise PermissionError("T168 recovery differs from the reviewed amendment")
    for key in ("t168_gpu_runtime", "t168_gpu_retry"):
        if auth.get(key) != amendment.get(key):
            raise PermissionError(f"{key} differs from the reviewed amendment")
    for source, digest in amendment["execution_source_sha256"].items():
        if _sha(ROOT / source) != digest: raise PermissionError(f"execution source changed: {source}")
    for field in ("leakage_review", "validation_review"):
        review_path = ROOT / auth[field]
        if _sha(review_path) != auth[field + "_sha256"]:
            raise PermissionError(f"{field} changed")
        review = _read(review_path)
        if review.get("verdict") != "PASS" or review.get("source_amendment_sha256") != auth["source_amendment_sha256"]:
            raise PermissionError(f"{field} does not admit this source")
    if _sha(ROOT / amendment["canonical_plan"]) != amendment["canonical_plan_sha256"]:
        raise PermissionError("canonical plan changed; reviewed policy amendment required")
    admission = auth["stage_admission"]
    if _sha(ROOT / admission["policy"]) != admission["policy_sha256"]:
        raise PermissionError("shared stage admission policy changed")
    policy = _read(ROOT / admission["policy"])
    if _sha(ROOT / admission["review"]) != admission["review_sha256"]:
        raise PermissionError("shared stage admission review changed")
    review = _read(ROOT / admission["review"])
    if (review.get("verdict") != "PASS" or review.get("policy_sha256") != admission["policy_sha256"]
            or _sha(ROOT / policy["implementation_path"]) != review.get("implementation_sha256")):
        raise PermissionError("shared stage admission review does not match current policy/source")
    consumer = policy["consumer_bindings"]["T01_R"]
    if admission["bindings"] != consumer["bindings"] or stage_plan() != consumer["ordered_scientific_stages"]:
        raise PermissionError("T01 stages differ from the reviewed consumer contract")
    for binding in admission["bindings"].values():
        worker = policy["workers"][binding["worker"]]
        if worker["task_id"] != "T01_R" or (ROOT / worker["output_directory"]).resolve() != EVIDENCE.resolve():
            raise PermissionError("stage worker belongs to another task or evidence root")
    checks = split["checks"]
    if any(checks[k] for k in ("fit8485_overlap_selection", "fit8485_overlap_evaluation", "fit8485_overlap_u512", "fit8192_overlap_u512")):
        raise ValueError("comparison leakage in split")
    return auth


class AuthorizedReader:
    """Only the exact union in the authorized candidate split can be read."""
    def __init__(self, auth, *, allowed_roles=None, heartbeat=None):
        requested = ("fit8485", "selection122", "evaluation146", "u512") if allowed_roles is None else tuple(allowed_roles)
        if allowed_roles is not None and not set(requested) <= set(auth.get("authorized_data_roles", ())):
            raise PermissionError("stage data roles exceed its authorization")
        from .data import footer_sha256, validate_schema
        from .paths import DEFAULT_CONFIG, load_data_paths
        import pyarrow.parquet as pq
        if auth.get("path_config_sha256") != _sha(DEFAULT_CONFIG): raise ValueError("paths config changed")
        path = load_data_paths().train.resolve()
        if str(path) != auth.get("train_path"): raise PermissionError("train path not explicitly bound")
        stat = path.stat()
        if stat.st_size != auth.get("train_bytes") or footer_sha256(path) != auth.get("train_footer_sha256"):
            raise ValueError("train identity changed")
        split = _read(SPLIT); roles = split["memberships"]
        self.allowed = frozenset(x for role in requested for x in roles[role])
        self.heartbeat = heartbeat
        self.groups = {seq: group for role in roles for seq, group in zip(roles[role], split["row_groups"][role])}
        self.path, self.stat = path, stat; self.parquet = pq.ParquetFile(path)
        validate_schema(self.parquet.schema_arrow, "train")

    def read(self, seq):
        if int(seq) not in self.allowed: raise PermissionError("sequence outside T01-R capability")
        if self.heartbeat is not None: self.heartbeat()
        current = self.path.stat()
        if (current.st_size, current.st_mtime_ns) != (self.stat.st_size, self.stat.st_mtime_ns): raise ValueError("source changed")
        table = self.parquet.read_row_group(self.groups[int(seq)], use_threads=False)
        keys, steps = table["seq_ix"].to_numpy(), table["step_in_seq"].to_numpy()
        mask = table["need_prediction"].to_numpy()
        if not (len(keys) == SEQUENCE_LENGTH and np.all(keys == seq) and np.array_equal(steps, np.arange(SEQUENCE_LENGTH)) and np.array_equal(mask, steps >= WARMUP)):
            raise ValueError("whole-sequence contract changed")
        x = np.ascontiguousarray(np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]), np.float32)
        y = np.ascontiguousarray(np.column_stack([table[name].to_numpy() for name in TARGET_NAMES]), np.float32)
        if not np.isfinite(x).all() or not np.isfinite(y[mask]).all(): raise ValueError("nonfinite source")
        return x, y, mask

    def close(self): self.parquet.close()


def fit_scaler(reader, ids):
    count = 0; mean = np.zeros(112, np.float64); m2 = np.zeros(112, np.float64)
    weight_sum = np.zeros(2, np.float64); scored = 0
    for seq in ids:
        x, y, mask = reader.read(seq); local = x.mean(0, dtype=np.float64); centered = x - local
        total = count + len(x); delta = local - mean
        m2 += np.einsum("ij,ij->j", centered, centered, dtype=np.float64) + delta * delta * count * len(x) / total
        mean += delta * len(x) / total; count = total
        clipped = np.clip(y[mask], -2, 2); weight_sum += np.abs(clipped).sum(0, dtype=np.float64); scored += int(mask.sum())
    scale = np.maximum(np.sqrt(np.maximum(m2 / count, 0)), 1e-6)
    return mean, scale, weight_sum / scored


class NeuralCache:
    def __init__(self, root, count=8192):
        self.root, self.count = Path(root), count
        _verify_cache(self.root)
        self.x = np.load(self.root / "x.npy", mmap_mode="r", allow_pickle=False)
        self.y = np.load(self.root / "y.npy", mmap_mode="r", allow_pickle=False)
        if self.x.shape != (count, SEQUENCE_LENGTH, 112) or self.y.shape != (count, SEQUENCE_LENGTH, 2):
            raise ValueError("neural cache shape changed")

    def batch(self, first, size=16):
        if first < 0 or first + size > self.count: raise IndexError(first)
        return np.array(self.x[first:first+size], copy=True), np.array(self.y[first:first+size], copy=True)


def build_neural_cache(reader, ids, output):
    output.mkdir(parents=True, exist_ok=False)
    x = np.lib.format.open_memmap(output / "x.npy", "w+", np.float32,
                                  (len(ids), SEQUENCE_LENGTH, 112))
    y = np.lib.format.open_memmap(output / "y.npy", "w+", np.float32,
                                  (len(ids), SEQUENCE_LENGTH, 2))
    for i, seq in enumerate(ids):
        raw, target, _ = reader.read(seq); x[i] = raw; y[i] = target
        if (i + 1) % 64 == 0: x.flush(); y.flush()
    x.flush(); y.flush(); del x, y
    marker = {"seq_ix": list(ids), "x_sha256": _sha(output / "x.npy", reader.heartbeat),
              "y_sha256": _sha(output / "y.npy", reader.heartbeat),
              "file_stat": _cache_stats(output)}
    _write(output / "ready.json", marker, exclusive=True)
    return NeuralCache(output, len(ids))


def _cache_stats(directory):
    return {name: {"bytes": (directory / name).stat().st_size,
                   "mtime_ns": (directory / name).stat().st_mtime_ns} for name in ("x.npy", "y.npy")}


def _verify_cache(directory, *, full_hash=False, heartbeat=None):
    """Check sealed local cache identity; full streaming SHA before its cleanup."""
    ready = _read(directory / "ready.json")
    if _cache_stats(directory) != ready["file_stat"]:
        raise ValueError("sealed cache metadata changed")
    if full_hash:
        for key in ("x", "y"):
            if _sha(directory / f"{key}.npy", heartbeat) != ready[f"{key}_sha256"]:
                raise ValueError("sealed cache content changed")
    return ready


def fit_cache_scaler(cache, count, heartbeat=None):
    if not 0 < count <= cache.count: raise ValueError("invalid scaler prefix")
    mean = np.zeros(112, np.float64); m2 = np.zeros(112, np.float64); rows = 0
    weight_sum = np.zeros(2, np.float64); scored = count * (SEQUENCE_LENGTH - WARMUP)
    for i in range(count):
        if heartbeat is not None: heartbeat()
        x = np.asarray(cache.x[i], np.float32); local = x.mean(0, dtype=np.float64); total = rows + len(x); delta = local - mean
        m2 += np.einsum("ij,ij->j", x - local, x - local, dtype=np.float64) + delta * delta * rows * len(x) / total
        mean += delta * len(x) / total; rows = total
        weight_sum += np.abs(np.clip(np.asarray(cache.y[i, WARMUP:], np.float64), -2, 2)).sum(0, dtype=np.float64)
    return mean, np.maximum(np.sqrt(np.maximum(m2 / rows, 0)), 1e-6), weight_sum / scored


def batch_orders(seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    starts = np.arange(0, 8192, 16)
    return [rng.permutation(starts).tolist() for _ in range(10)]


def fit_neural(cache, scaler, weight_mean, *, family, seed, order_seed,
               output: Path, epochs=10, chunk=512, learning_rate=3e-4,
               continuation=False, resume_from=None, heartbeat=None):
    """Exact fixed-checkpoint trainer; no Tune/epoch selection and no fallback."""
    if not torch.cuda.is_available(): raise RuntimeError("authorized T01-R fit requires CUDA")
    model = (LegacyGRU(seed) if family == "gru" else LegacyMinGRU(seed)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    start_epoch = 1
    if continuation or resume_from is not None:
        saved = torch.load(resume_from or output / "epoch-010.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        if continuation:
            for group in optimizer.param_groups: group["lr"] = 1e-4
        torch.set_rng_state(saved["cpu_rng"]); torch.cuda.set_rng_state_all(saved["cuda_rng"])
        start_epoch = int(saved["epoch"]) + 1
        if continuation and resume_from is None: epochs = 12
    output.mkdir(parents=True, exist_ok=True); orders = batch_orders(order_seed)
    mean, scale = scaler; history = _read(output / "history.json") if (output / "history.json").is_file() else []
    for epoch in range(start_epoch, epochs + 1):
        starts = orders[epoch - 1] if family == "gru" and epoch <= 10 else list(range(0, 8192, 16))
        losses, steps = 0.0, 0
        for first in starts:
            if heartbeat is not None: heartbeat()
            raw, target = cache.batch(first)
            x = np.clip((raw.astype(np.float64) - mean) / scale, -10, 10).astype(np.float32)
            y = np.clip(target, -2, 2).astype(np.float32)
            xb, yb = torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda(); state = None
            for begin in range(0, SEQUENCE_LENGTH, chunk):
                if heartbeat is not None: heartbeat()
                optimizer.zero_grad(set_to_none=True); prediction, state = model.forward_chunk(xb[:, begin:begin+chunk], state)
                loss = weighted_mse(prediction, yb[:, begin:begin+chunk], weight_mean, first_step=begin)
                if not torch.isfinite(loss): raise FloatingPointError("nonfinite neural loss")
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True); optimizer.step()
                state = model.detach_state(state); losses += float(loss.detach()); steps += 1
            del xb, yb, state
        torch.cuda.synchronize(); checkpoint = output / f"epoch-{epoch:03d}.pt"
        if checkpoint.exists(): raise FileExistsError("never overwrite a durable epoch")
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"family": family, "seed": seed, "epoch": epoch,
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all()}, temporary)
        temporary.replace(checkpoint)
        history.append({"epoch": epoch, "steps": steps, "mean_loss": losses / steps, "checkpoint_sha256": _sha(checkpoint)})
        _write(output / "history.json", history)
    model.cpu(); del optimizer; torch.cuda.empty_cache(); gc.collect()
    return model


def predict_neural(model, reader, ids, scaler):
    mean, scale = scaler; model = model.cuda().eval(); result = np.empty((len(ids), SEQUENCE_LENGTH, 2), np.float32)
    with torch.inference_mode():
        for i, seq in enumerate(ids):
            x, _, _ = reader.read(seq)
            transformed = np.clip((x.astype(np.float64) - mean) / scale, -10, 10).astype(np.float32)
            tensor = torch.from_numpy(transformed)[None].cuda()
            prediction, _ = model.forward_chunk(tensor); result[i] = np.clip(prediction[0].cpu().numpy(), -2, 2)
    model.cpu(); torch.cuda.empty_cache(); return result


def prepare_t168(reader, ids, output: Path, *, reuse_allocation=False):
    """Fit-only feature preparation; it does not reserve or use a model GPU."""
    first64 = [reader.read(seq) for seq in ids[:64]]
    structure = select_t168_structure(first64, list(FEATURE_NAMES)); anchors = structure["anchors"]
    count = 0; mean = np.zeros(8); m2 = np.zeros(8)
    for seq in ids:
        x, _, mask = reader.read(seq); values = x[mask][:, anchors].astype(np.float64)
        local = values.mean(0); total = count + len(values); delta = local - mean
        m2 += ((values - local) ** 2).sum(0) + delta * delta * count * len(values) / total
        mean += delta * len(values) / total; count = total
    schema = list(FEATURE_NAMES)
    for name in structure["anchor_names"]:
        schema.append(f"T_{name}_d1")
        for width in structure["windows"]:
            schema.extend((f"T_{name}_h{width}_delta", f"T_{name}_h{width}_resid", f"T_{name}_h{width}_vol"))
    frozen = {**structure, "mean": mean.tolist(), "std": np.maximum(np.sqrt(m2 / count), 1e-6).tolist(),
              "schemas": {"F0_T": schema}}
    output.mkdir(parents=True, exist_ok=True)
    if reuse_allocation:
        if _read(output / "frozen_features.json") != frozen:
            raise ValueError("T168 frozen features differ from the interrupted attempt")
    else:
        _write(output / "frozen_features.json", frozen)
    rows = len(ids) * (SEQUENCE_LENGTH - WARMUP)
    mode = "r+" if reuse_allocation else "w+"
    xmap = np.lib.format.open_memmap(output / "x.npy", mode, np.float32, (rows, 168))
    ymap = np.lib.format.open_memmap(output / "y.npy", mode, np.float32, (rows, 2)); offset = 0
    transform = T168(frozen)
    for index, seq in enumerate(ids, 1):
        x, y, mask = reader.read(seq); stop = offset + int(mask.sum())
        xmap[offset:stop] = transform.transform(x)[mask]; ymap[offset:stop] = np.clip(y[mask], -2, 2); offset = stop
        if reuse_allocation and index % 256 == 0:
            _ledger("recovery_replayed", stage="t168_prepare", sequences=index, total=len(ids))
    xmap.flush(); ymap.flush()
    del xmap, ymap, first64; gc.collect()
    ready = {"seq_ix": list(ids), "rows": rows, "frozen_features_sha256": _sha(output / "frozen_features.json"),
             "x_sha256": _sha(output / "x.npy", reader.heartbeat),
             "y_sha256": _sha(output / "y.npy", reader.heartbeat), "file_stat": _cache_stats(output)}
    _write(output / "ready.json", ready, exclusive=True)
    return frozen


def _t168_opencl_minimum_bytes(dataset):
    """Read v4.7.0's bin-group metadata before it allocates GPU buffers."""
    import ctypes as ct
    import struct
    from lightgbm.basic import _LIB, _safe_call

    buffer, length = ct.c_void_p(), ct.c_int32()
    _safe_call(_LIB.LGBM_DatasetSerializeReferenceToBinary(dataset._handle, ct.byref(buffer), ct.byref(length)))
    try:
        def read(offset, count):
            if offset < 0 or count < 0 or offset + count > length.value:
                raise ValueError("invalid LightGBM reference layout")
            item = ct.c_uint8()
            out = bytearray()
            for index in range(offset, offset + count):
                _safe_call(_LIB.LGBM_ByteBufferGetAt(buffer, ct.c_int32(index), ct.byref(item)))
                out.append(item.value)
            return out

        token = b"______LightGBM_Binary_Serialized_Token______\n"
        def align(n):
            return (n + 7) // 8 * 8

        token_end = align(len(token))
        if read(0, len(token)) != token or read(token_end, 2) != b"v1":
            raise ValueError("unsupported LightGBM reference format")
        header = token_end + align(2) + 8
        header_size, = struct.unpack("<Q", read(header - 8, 8))
        rows, = struct.unpack("<i", read(header, 4))
        used, = struct.unpack("<i", read(header + 8, 4))
        features, = struct.unpack("<i", read(header + 16, 4))
        groups_at = header + 10 * 8 + align(features * 4)
        groups, = struct.unpack("<i", read(groups_at, 4))
        if rows != dataset.num_data() or features != 168 or not 0 < groups <= used <= features:
            raise ValueError("LightGBM reference does not match the T168 dataset")
        boundaries_at = groups_at + 8 + 3 * align(used * 4)
        boundaries = struct.unpack(f"<{groups + 1}Q", read(boundaries_at, (groups + 1) * 8))
        offset = header + header_size
        dense_bins = []
        for index in range(groups):
            size, = struct.unpack("<Q", read(offset, 8))
            flag = read(offset + 8, 1)[0]
            if size < 32 or flag not in (0, 1):
                raise ValueError("invalid LightGBM feature group metadata")
            if not flag:
                dense_bins.append(boundaries[index + 1] - boundaries[index])
            offset += 8 + size
        if offset != length.value or not dense_bins or not 0 < max(dense_bins) <= 256:
            raise RuntimeError("T168 has no usable OpenCL feature layout")
        pack = 8 if max(dense_bins) <= 16 else 4
        features_bytes = 4 * ((len(dense_bins) + pack - 1) // pack) * rows
        # OpenCL also allocates one float gradient, one float Hessian and one
        # int32 index per row. Workspaces and prefetch padding add to this.
        return features_bytes + 12 * rows, len(dense_bins)
    finally:
        _safe_call(_LIB.LGBM_ByteBufferFree(buffer))


def fit_t168_target(output: Path, target: int, heartbeat=None, *, vram_limit=None):
    """One unchanged 300-tree target fit, admitted as its own GPU stage."""
    if target not in (0, 1): raise ValueError("unknown T168 target")
    _verify_cache(output)
    frozen = _read(output / "frozen_features.json"); schema = frozen["schemas"]["F0_T"]
    xmap = np.load(output / "x.npy", mmap_mode="r", allow_pickle=False)
    ymap = np.load(output / "y.npy", mmap_mode="r", allow_pickle=False)
    import lightgbm as lgb
    params = {"objective":"regression", "learning_rate":.05, "num_leaves":31, "max_depth":8,
              "min_data_in_leaf":100, "max_bin":63, "bagging_fraction":1.0, "bagging_freq":0,
              "feature_fraction":1.0, "device_type":"gpu", "num_threads":8, "seed":17,
              "data_random_seed":17, "feature_fraction_seed":17, "bagging_seed":17,
              "verbosity":1, "gpu_platform_id":0, "gpu_device_id":0, "gpu_use_dp":True}
    absolute = np.abs(np.asarray(ymap, np.float64)); means = absolute.mean(0)
    data = lgb.Dataset(xmap, label=np.asarray(ymap[:, target]), weight=(absolute[:, target] / means[target]).astype(np.float32), feature_name=schema, params=params)
    if vram_limit is not None:
        data.construct()
        required, dense_groups = _t168_opencl_minimum_bytes(data)
        if required > vram_limit:
            raise MemoryError(f"T168 OpenCL requires at least {required} VRAM bytes for {dense_groups} dense groups; lease allows {vram_limit}")
    callbacks = [] if heartbeat is None else [lambda environment: heartbeat()]
    model = lgb.train(params, data, num_boost_round=300, keep_training_booster=True, callbacks=callbacks)
    model.save_model(str(output / f"t{target}.txt")); model.free_dataset()
    del data, absolute, xmap, ymap; gc.collect()
    return model


def cleanup_manifest(paths, manifest_path: Path):
    """Delete only explicit task-owned scratch after caller proves zero consumers."""
    root = EVIDENCE.resolve(); records = []
    for value in paths:
        path = Path(value).resolve()
        if not path.is_relative_to(root) or path == root or path.is_symlink() or not path.name:
            raise ValueError("unsafe cleanup target")
        size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else path.stat().st_size
        records.append({"path": path.relative_to(root).as_posix(), "bytes": size})
    before = shutil.disk_usage(ROOT).free
    for value in paths:
        path = Path(value).resolve(); shutil.rmtree(path) if path.is_dir() else path.unlink()
    _write(manifest_path, {"deleted": records, "zero_consumers_confirmed": True,
                           "disk_free_before": before,
                           "disk_free_after": shutil.disk_usage(ROOT).free}, exclusive=True)


def _load_model(family, seed, checkpoint):
    model = LegacyGRU(seed) if family == "gru" else LegacyMinGRU(seed)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"], strict=True); return model.eval()


def _wp(prediction, target, mask):
    from .metric import GlobalWeightedPearson
    metric = GlobalWeightedPearson()
    for p, y, selected in zip(prediction, target, mask, strict=True):
        metric.update(y, p, selected)
    return metric.result()


def _predict_all(reader, roles, gru_scaler, mingru_scaler, models, forest, frozen, output, *, control_predictions=None):
    from .research_gpu_trees import CudaLightGBMRegressor, CudaRegressorPair
    from .research_t01_gpu import A16CudaPredictor
    output.mkdir(parents=True, exist_ok=True); transform = T168(frozen)
    device_models = {name: model.cuda().eval() for name, model in models.items()}
    forest_cuda = forest if hasattr(forest, "predict_tensor") else CudaRegressorPair(*(
        CudaLightGBMRegressor(model, device="cuda") for model in forest
    ))
    from contextlib import nullcontext

    control_context = A16CudaPredictor() if control_predictions is None else nullcontext()
    with control_context as a16, torch.inference_mode():
        for role, ids in roles.items():
            shape = (len(ids), SEQUENCE_LENGTH, 2)
            mg14 = np.lib.format.open_memmap(output / f"{role}.mg14.npy", "w+", np.float32, shape)
            control = np.lib.format.open_memmap(output / f"{role}.a16.npy", "w+", np.float32, shape)
            targets = np.lib.format.open_memmap(output / f"{role}.targets.npy", "w+", np.float32, shape)
            masks = np.lib.format.open_memmap(output / f"{role}.mask.npy", "w+", np.bool_, (len(ids), SEQUENCE_LENGTH))
            for i, seq in enumerate(ids):
                raw, y, mask = reader.read(seq)
                scaled = np.clip((raw.astype(np.float64) - gru_scaler[0]) / gru_scaler[1], -10, 10).astype(np.float32)
                min_scaled = np.clip((raw.astype(np.float64) - mingru_scaler[0]) / mingru_scaler[1], -10, 10).astype(np.float32)
                tensor = torch.from_numpy(scaled)[None].cuda(); min_tensor = torch.from_numpy(min_scaled)[None].cuda(); leaves = []
                tf = transform.transform(raw)
                leaves.append(forest_cuda.predict_tensor(tf).clamp(-2, 2).to(dtype=torch.float32))
                for name in ("e10_s17", "e10_s19", "mingru", "e12_s17", "e12_s19", "order2_s17", "order2_s19"):
                    prediction, _ = device_models[name].forward_chunk(min_tensor if name == "mingru" else tensor)
                    leaves.append(prediction[0].clamp(-2, 2))
                mg14[i] = mg14_dag_cuda(leaves).cpu().numpy()
                control[i] = a16.predict(raw) if control_predictions is None else control_predictions[i]
                targets[i] = y; masks[i] = mask
            for array in (mg14, control, targets, masks): array.flush()
            _write(output / f"{role}.json", {"seq_ix": ids, "files_sha256": {
                "mg14": _sha(output / f"{role}.mg14.npy"), "a16": _sha(output / f"{role}.a16.npy"),
                "targets": _sha(output / f"{role}.targets.npy"), "mask": _sha(output / f"{role}.mask.npy")}})
    for model in device_models.values(): model.cpu()
    torch.cuda.empty_cache()


def _select_and_score(roles, predictions, *, selected_alpha=None, save_blends=False, heartbeat=None):
    if not torch.cuda.is_available():
        raise RuntimeError("T01 learned blend selection and inference require CUDA")
    arrays = {}
    for role in roles:
        arrays[role] = {name: np.load(predictions / f"{role}.{name}.npy", mmap_mode="r", allow_pickle=False)
                        for name in ("mg14", "a16", "targets", "mask")}
    selected = None if selected_alpha is None else list(selected_alpha)
    if selected is not None and (len(selected) != 2 or any(value not in [i / 20 for i in range(21)] for value in selected)):
        raise ValueError("selected weights are outside the frozen per-target grid")
    if selected is None:
        with torch.inference_mode():
            selection = arrays["selection122"]
            mg14 = torch.tensor(np.asarray(selection["mg14"]), dtype=torch.float32, device="cuda")
            a16 = torch.tensor(np.asarray(selection["a16"]), dtype=torch.float32, device="cuda")
            candidates = []
            for step in range(21):
                if heartbeat is not None: heartbeat()
                alpha = step / 20
                # Separate float32 multiplies/add preserve the frozen blend arithmetic.
                p = (mg14 * np.float32(alpha) + a16 * np.float32(1-alpha)).clamp(-2, 2)
                # CPU scoring is permitted; fitted weights and model operations stay on CUDA.
                metric = _wp(p.cpu().numpy(), selection["targets"], selection["mask"])
                candidates.append((metric["wp_t0"], metric["wp_t1"]))
            scores = torch.tensor(candidates, dtype=torch.float64, device="cuda")
            if metric["undefined_targets"] or not bool(torch.isfinite(scores).all()):
                raise ValueError("undefined Selection122 blend score")
            # Ascending grid plus first argmax implements the frozen smaller-alpha tie break.
            selected = [int(index) / 20 for index in torch.argmax(scores, dim=0).cpu().tolist()]
            del mg14, a16, p, scores
    result = {"selected_alpha": selected, "roles": {}}
    for role, values in arrays.items():
        if heartbeat is not None: heartbeat()
        with torch.inference_mode():
            mg14 = torch.tensor(np.asarray(values["mg14"]), dtype=torch.float32, device="cuda")
            a16 = torch.tensor(np.asarray(values["a16"]), dtype=torch.float32, device="cuda")
            alpha = torch.tensor(selected, dtype=torch.float32, device="cuda")
            complement = torch.tensor([1-value for value in selected], dtype=torch.float32, device="cuda")
            blend = (mg14 * alpha + a16 * complement).clamp(-2, 2).cpu().numpy()
            del mg14, a16, alpha, complement
        if save_blends:
            np.save(predictions / f"{role}.blend.npy", blend)
        result["roles"][role] = {"T01-R": _wp(blend, values["targets"], values["mask"]),
                                  "A16": _wp(values["a16"], values["targets"], values["mask"]),
                                  "MG14-R": _wp(values["mg14"], values["targets"], values["mask"])}
        result["roles"][role]["delta_to_A16"] = {k: result["roles"][role]["T01-R"][k] - result["roles"][role]["A16"][k]
                                                    for k in ("wp_t0", "wp_t1", "wp")}
    torch.cuda.empty_cache()
    return result



def stage_plan():
    """Exact r2 work, split at durable checkpoints; no U512 stage is exposed."""
    result = []
    def add(stage, request, **arguments):
        result.append({"id": stage, "request": request, **arguments})
    add("t168_prepare", "t168_prepare")
    for target in (0, 1): add(f"t168_fit_t{target}", "t168_fit", target=target)
    add("t168_cleanup", "sealing")
    add("neural_cache", "neural_cache")
    add("scalers", "scalers")
    for order, order_seed in (("order1", 2026102401), ("order2", 2026102402)):
        for seed in (17, 19):
            for epoch in range(1, 11):
                add(f"gru_{order}_s{seed}_e{epoch:02d}", "neural_fit", family="gru",
                    folder=f"gru_{order}_s{seed}", seed=seed, epoch=epoch, order_seed=order_seed,
                    chunk=512, learning_rate=3e-4, continuation=False)
    for epoch in range(1, 9):
        add(f"mingru_s17_e{epoch:02d}", "neural_fit", family="mingru", folder="mingru",
            seed=17, epoch=epoch, order_seed=0, chunk=1024, learning_rate=1e-3, continuation=False)
    for seed in (17, 19):
        for epoch in (11, 12):
            add(f"gru_order1_s{seed}_e{epoch:02d}", "neural_fit", family="gru",
                folder=f"gru_order1_s{seed}", seed=seed, epoch=epoch, order_seed=2026102401,
                chunk=512, learning_rate=1e-4, continuation=True)
    add("neural_cleanup", "sealing")
    add("selection_predict", "prediction", role="selection122")
    add("selection_fit", "learned_blend", role="selection122")
    add("evaluation_predict", "prediction", role="evaluation146")
    add("evaluation_apply", "learned_blend", role="evaluation146")
    add("diagnostics", "diagnostics")
    return result


def _configure_backend(freeze):
    """Called only after GPU admission, before any model is constructed."""
    import importlib.metadata
    expected = freeze["device_policy"]
    actual = {"torch": torch.__version__, "cuda": torch.version.cuda,
              "cudnn": torch.backends.cudnn.version(),
              "lightgbm": importlib.metadata.version("lightgbm"),
              "catboost": importlib.metadata.version("catboost")}
    if any(actual[key] != expected[key] for key in actual):
        raise RuntimeError("frozen backend version changed")
    if not torch.cuda.is_available(): raise RuntimeError("T01 research requires CUDA")
    torch.cuda.set_device(expected["device_index"])
    if (torch.cuda.get_device_name() != expected["device_name"]
            or list(torch.cuda.get_device_capability()) != expected["compute_capability"]):
        raise RuntimeError("frozen CUDA device changed")
    torch.backends.cudnn.deterministic = expected["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = expected["cudnn_benchmark"]
    return {**actual, "device": torch.cuda.get_device_name(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark}


def _ledger(event, *, evidence=None, **details):
    path = (EVIDENCE if evidence is None else evidence) / "ledger.jsonl"
    previous = "0" * 64; index = 0
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        if lines:
            last = json.loads(lines[-1]); previous = last["sha256"]; index = last["index"] + 1
    value = {"index": index, "previous_sha256": previous, "unix": time.time(), "event": event, **details}
    value["sha256"] = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush(); os.fsync(stream.fileno())
    return value


def _next_stage(amendment):
    for stage in stage_plan():
        marker = EVIDENCE / "stages" / (stage["id"] + ".complete.json")
        if not marker.exists(): return stage
        receipt = _read(marker)
        same_source = receipt.get("execution_source_sha256") == amendment["execution_source_sha256"]
        transfer = amendment.get("checkpoint_source_transfer", {}).get(stage["id"])
        if (receipt.get("freeze_sha256") != _sha(FREEZE)
                or receipt.get("split_sha256") != _sha(SPLIT)
                or not (same_source or transfer == _sha(marker))):
            raise ValueError("completed stage needs reviewed source/provenance transfer")
        for relative, digest in receipt["durable_files_sha256"].items():
            if _sha(EVIDENCE / relative) != digest:
                raise ValueError(f"durable stage artifact changed: {relative}")
    return None


def _scalers(*, evidence=None):
    evidence = EVIDENCE if evidence is None else evidence
    result = []
    for name in ("gru_scaler", "mingru_scaler"):
        with np.load(evidence / f"{name}.npz", allow_pickle=False) as values:
            result.append(tuple(values[key].copy() for key in ("mean", "scale", "weight_mean")))
    return result


def _prediction_models(*, evidence=None, forest_factory=None):
    evidence = EVIDENCE if evidence is None else evidence
    import lightgbm as lgb
    models = {}
    for name, folder, epoch, family, seed in (
        ("e10_s17", "gru_order1_s17", 10, "gru", 17),
        ("e10_s19", "gru_order1_s19", 10, "gru", 19),
        ("order2_s17", "gru_order2_s17", 10, "gru", 17),
        ("order2_s19", "gru_order2_s19", 10, "gru", 19),
        ("mingru", "mingru", 8, "mingru", 17),
        ("e12_s17", "gru_order1_s17", 12, "gru", 17),
        ("e12_s19", "gru_order1_s19", 12, "gru", 19),
    ):
        models[name] = _load_model(family, seed, evidence / folder / f"epoch-{epoch:03d}.pt")
    if forest_factory is not None:
        return models, forest_factory()
    return models, [lgb.Booster(model_file=str(evidence / "t168" / f"t{q}.txt")) for q in (0, 1)]


def _verify_prediction_role(role, ids, heartbeat, *, evidence=None):
    evidence = EVIDENCE if evidence is None else evidence
    directory = evidence / "predictions"
    receipt = _read(directory / f"{role}.json")
    if receipt["seq_ix"] != list(ids): raise ValueError("prediction order differs from frozen membership")
    for name, digest in receipt["files_sha256"].items():
        if _sha(directory / f"{role}.{name}.npy", heartbeat) != digest:
            raise ValueError("sealed prediction artifact changed")


def _diagnostics(members, heartbeat, *, evidence=None, freeze_path=None):
    evidence = EVIDENCE if evidence is None else evidence
    freeze_path = FREEZE if freeze_path is None else freeze_path
    from .metric import GlobalWeightedPearson
    from .research import MOMENT_NAMES, paired_comparison
    from .research_t05 import weighted_error_diversity
    role = "evaluation146"; predictions = evidence / "predictions"
    _verify_prediction_role(role, members[role], heartbeat, evidence=evidence)
    values = {name: np.load(predictions / f"{role}.{name}.npy", mmap_mode="r", allow_pickle=False)
              for name in ("mg14", "a16", "blend", "targets", "mask")}
    metrics = {}; outputs = []
    for name in ("mg14", "a16", "blend"):
        directory = evidence / "evaluation_diagnostics" / name
        directory.mkdir(parents=True, exist_ok=True)
        total = GlobalWeightedPearson(); moments = []
        for y, p, mask in zip(values["targets"], values[name], values["mask"], strict=True):
            heartbeat(); total.update(y, p, mask)
            sequence = GlobalWeightedPearson(); sequence.update(y, p, mask)
            moments.append(np.stack([getattr(sequence, key) for key in MOMENT_NAMES]))
        output = directory / "moments.npz"
        np.savez(output, seq_ix=np.asarray(members[role], np.int64), moments=np.stack(moments), names=np.asarray(MOMENT_NAMES))
        outputs.append(output); metrics[name] = total.result()
    delta = {key: metrics["blend"][key] - metrics["a16"][key] for key in ("wp", "wp_t0", "wp_t1")}
    accepted = delta["wp"] > 0 and delta["wp_t0"] >= 0 and delta["wp_t1"] >= 0
    result = {
        "status": "EVALUATION_COMPLETE_PENDING_SEPARATE_U512" if accepted else "STOPPED_BY_EVALUATION_GATE",
        "freeze_sha256": _sha(freeze_path), "split_sha256": _sha(SPLIT),
        "control": "A16-GPU-R1", "evaluation_membership_sha256": _read(SPLIT)["membership_sha256"][role],
        "selected_alpha": _read(evidence / "selection.freeze.json")["selected_alpha"],
        "metrics": metrics, "delta_to_A16": delta,
        "paired_intervals": paired_comparison(evidence / "evaluation_diagnostics/blend", evidence / "evaluation_diagnostics/a16"),
        "error_diversity": weighted_error_diversity(values["targets"].reshape(-1, 2), values["mg14"].reshape(-1, 2),
                                                    values["a16"].reshape(-1, 2), values["mask"].reshape(-1)),
        "u512_scored": False, "independent_holdout_claim": False,
        "evaluation_kind": "predeclared disjoint development confirmation",
    }
    _write(evidence / "result.json", result, exclusive=True)
    return outputs + [evidence / "result.json"]


def _execute_stage(stage, auth, lease, *, evidence=None, freeze_path=None, forest_factory=None,
                   feature_path=None, control_artifact_sha256=None):
    evidence = EVIDENCE if evidence is None else evidence
    freeze_path = FREEZE if freeze_path is None else freeze_path
    members = _read(SPLIT)["memberships"]; name = stage["id"]; request = stage["request"]
    heartbeat = lease.check
    reader = None
    try:
        if name == "t168_prepare":
            reader = AuthorizedReader(auth, allowed_roles=["fit8485"], heartbeat=heartbeat)
            prepare_t168(reader, members["fit8485"], evidence / "t168",
                         reuse_allocation=bool(auth.get("t168_recovery")))
            return [evidence / "t168/ready.json", evidence / "t168/frozen_features.json"]
        if request == "t168_fit":
            model = fit_t168_target(evidence / "t168", stage["target"], heartbeat,
                                    vram_limit=lease.entry["vram_limit"])
            del model; gc.collect()
            return [evidence / "t168" / f"t{stage['target']}.txt"]
        if name == "t168_cleanup":
            _verify_cache(evidence / "t168", full_hash=True, heartbeat=heartbeat)
            cleanup_manifest([evidence / "t168/x.npy", evidence / "t168/y.npy"], evidence / "cleanup.t168.json")
            return [evidence / "cleanup.t168.json"]
        if name == "neural_cache":
            reader = AuthorizedReader(auth, allowed_roles=["fit8192"], heartbeat=heartbeat)
            cache = build_neural_cache(reader, members["fit8192"], evidence / "neural_cache")
            del cache
            # Keep the durable cache receipt outside scratch, so later cleanup preserves provenance.
            _write(evidence / "neural_cache.ready.json", _read(evidence / "neural_cache/ready.json"), exclusive=True)
            return [evidence / "neural_cache.ready.json"]
        if name == "scalers":
            cache = NeuralCache(evidence / "neural_cache")
            for scaler_name, count in (("gru_scaler", 2048), ("mingru_scaler", 8192)):
                values = fit_cache_scaler(cache, count, heartbeat)
                np.savez(evidence / f"{scaler_name}.npz", mean=values[0], scale=values[1], weight_mean=values[2])
            del cache
            return [evidence / "gru_scaler.npz", evidence / "mingru_scaler.npz"]
        if request == "neural_fit":
            cache = NeuralCache(evidence / "neural_cache")
            scaler = _scalers(evidence=evidence)[stage["family"] == "mingru"]
            folder = evidence / stage["folder"]; epoch = stage["epoch"]
            previous = None if epoch == 1 else folder / f"epoch-{epoch-1:03d}.pt"
            model = fit_neural(cache, scaler[:2], scaler[2], family=stage["family"], seed=stage["seed"],
                               order_seed=stage["order_seed"], output=folder, epochs=epoch,
                               chunk=stage["chunk"], learning_rate=stage["learning_rate"],
                               continuation=stage["continuation"], resume_from=previous, heartbeat=heartbeat)
            del model, cache; gc.collect()
            return [folder / f"epoch-{epoch:03d}.pt"]
        if name == "neural_cleanup":
            _verify_cache(evidence / "neural_cache", full_hash=True, heartbeat=heartbeat)
            cleanup_manifest([evidence / "neural_cache"], evidence / "cleanup.neural_cache.json")
            return [evidence / "cleanup.neural_cache.json"]
        if request == "prediction":
            role = stage["role"]
            if role == "evaluation146" and not (evidence / "selection.freeze.json").is_file():
                raise PermissionError("Evaluation146 remains sealed until Selection weights are durable")
            if control_artifact_sha256 is None:
                control_artifact_sha256 = _read(ROOT / auth["source_amendment"])["control_artifact_sha256"]
            for relative, digest in control_artifact_sha256.items():
                if _sha(ROOT / relative, heartbeat) != digest:
                    raise ValueError("A16-GPU-R1 control artifact changed")
            reader = AuthorizedReader(auth, allowed_roles=[role], heartbeat=heartbeat)
            scalers = _scalers(evidence=evidence); models, forest = _prediction_models(evidence=evidence, forest_factory=forest_factory)
            _predict_all(reader, {role: members[role]}, scalers[0][:2], scalers[1][:2], models, forest,
                         _read(feature_path if feature_path is not None else evidence / "t168/frozen_features.json"), evidence / "predictions")
            del models, forest
            return [evidence / "predictions" / f"{role}.json"]
        if request == "learned_blend":
            role = stage["role"]; selected = None
            _verify_prediction_role(role, members[role], heartbeat, evidence=evidence)
            if role == "evaluation146": selected = _read(evidence / "selection.freeze.json")["selected_alpha"]
            result = _select_and_score({role: members[role]}, evidence / "predictions", selected_alpha=selected,
                                       save_blends=True, heartbeat=heartbeat)
            output = evidence / ("selection.freeze.json" if selected is None else "evaluation.metrics.json")
            result.update(freeze_sha256=_sha(freeze_path), prediction_manifest_sha256=_sha(evidence / "predictions" / f"{role}.json"))
            _write(output, result, exclusive=True)
            return [output, evidence / "predictions" / f"{role}.blend.npy"]
        if name == "diagnostics": return _diagnostics(members, heartbeat, evidence=evidence, freeze_path=freeze_path)
        raise ValueError("unknown frozen stage")
    finally:
        if reader is not None: reader.close()


def _authorize_stage(auth, stage):
    """A launch capability grants named stages, never the whole pending recipe."""
    allowed = auth.get("authorized_stage_ids")
    if not isinstance(allowed, list) or stage["id"] not in allowed:
        raise PermissionError("next stage is outside this execution authorization")
    request = stage["request"]
    required = []
    if request in ("t168_prepare", "neural_cache", "prediction"):
        required.append("data_access_permission")
    if request in ("t168_fit", "scalers", "neural_fit") or stage["id"] == "selection_fit":
        required.append("fit_permission")
    if stage.get("role") == "selection122": required.append("selection_scoring_permission")
    if stage.get("role") == "evaluation146" or request == "diagnostics":
        required.append("evaluation_scoring_permission")
    if any(auth.get(field) is not True for field in required):
        raise PermissionError("stage permissions are incomplete")


def _t168_recovery_paths(auth, stage):
    recovery = auth.get("t168_recovery")
    if recovery is None:
        return ()
    if stage["id"] != "t168_prepare" or auth["authorized_stage_ids"] != ["t168_prepare"]:
        raise PermissionError("T168 recovery authorizes only preparation")
    from .research_parallel import _owned_path

    directory = EVIDENCE / "t168"
    ledger = EVIDENCE / "ledger.jsonl"
    started = EVIDENCE / "stages/t168_prepare.started.json"
    for path in (directory / "frozen_features.json", ledger, started):
        _owned_path(ROOT, path.relative_to(ROOT))
    if (directory.joinpath("ready.json").exists() or _sha(ledger) != recovery["ledger_sha256"]
            or _sha(started) != recovery["started_sha256"]
            or _sha(directory / "frozen_features.json") != recovery["features_sha256"]
            or _cache_stats(directory) != recovery["file_stat"]):
        raise PermissionError("interrupted T168 evidence changed")
    last = json.loads(ledger.read_text(encoding="utf-8").splitlines()[-1])
    if last["stage"] != "t168_prepare" or last["event"] != "stage_failed":
        raise PermissionError("T168 recovery requires an interrupted attempt")
    rows = len(_read(SPLIT)["memberships"]["fit8485"]) * (SEQUENCE_LENGTH - WARMUP)
    paths = []
    for name, width in (("x.npy", 168), ("y.npy", 2)):
        path = directory / name
        _owned_path(ROOT, path.relative_to(ROOT))
        if path.is_symlink() or not path.is_file():
            raise ValueError("T168 recovery requires regular cache files")
        array = np.lib.format.open_memmap(path, mode="r")
        if array.shape != (rows, width) or array.dtype != np.float32 or not array.flags.c_contiguous:
            raise ValueError("T168 recovery cache header differs from the frozen layout")
        if path.stat().st_size != array.offset + array.nbytes:
            raise ValueError("T168 recovery cache length differs from its header")
        del array
        paths.append(path.relative_to(ROOT))
    return tuple(paths)


def _t168_gpu_retry_started(auth, stage, started):
    retry = auth.get("t168_gpu_retry")
    if retry is None:
        return started
    if stage["id"] != "t168_fit_t0" or auth["authorized_stage_ids"] != [stage["id"]]:
        raise PermissionError("GPU retry covers only the failed t0 stage")
    ledger = EVIDENCE / "ledger.jsonl"
    if (_sha(started) != retry["started_sha256"] or _sha(ledger) != retry["ledger_sha256"]
            or (EVIDENCE / "t168/t0.txt").exists()):
        raise PermissionError("failed GPU fit evidence changed")
    last = json.loads(ledger.read_text(encoding="utf-8").splitlines()[-1])
    if (last["stage"] != stage["id"] or last["event"] != "stage_failed"
            or not last["error"].startswith("LightGBMError: GPU Tree Learner was not enabled")):
        raise PermissionError("GPU retry requires the recorded missing-backend failure")
    return started.with_name(f"{stage['id']}.retry-{retry['started_sha256'][:16]}.started.json")


def _require_t168_gpu_runtime(auth):
    from .research_parallel import _owned_path
    import lightgbm as lgb

    runtime = auth.get("t168_gpu_runtime")
    if not isinstance(runtime, dict):
        raise PermissionError("T168 fit requires a probed and bound GPU runtime")
    path = _owned_path(ROOT, runtime["path"])
    if (Path(lgb.basic._LIB._name).resolve() != path.resolve()
            or _sha(path) != runtime["sha256"] or lgb.__version__ != runtime["version"]):
        raise PermissionError("loaded LightGBM runtime differs from the GPU probe")


def run(stage_id=None, *, authorization_path=None):
    """Run exactly one admitted stage; process exit releases retained runtimes."""
    from .research_parallel import WorkerPool
    auth_path = AUTHORIZATION if authorization_path is None else Path(authorization_path)
    auth = inspect_authorization() if authorization_path is None else inspect_authorization(auth_path)
    if auth.get("numerical_execution_enabled") is not True:
        raise PermissionError("current dispatch is preparation-only; numerical execution is disabled")
    amendment = _read(ROOT / auth["source_amendment"])
    stage = _next_stage(amendment)
    if stage is None: return _read(EVIDENCE / "result.json")
    if stage_id is not None and stage_id != stage["id"]:
        raise PermissionError(f"only the next frozen stage is reachable: {stage['id']}")
    _authorize_stage(auth, stage)
    admission = auth["stage_admission"]; binding = admission["bindings"][stage["request"]]
    pool = WorkerPool(ROOT / admission["policy"])
    spec = pool.policy["workers"][binding["worker"]]["stages"][binding["stage"]]
    if pool.policy.get("schema") != "parallel_stage_requests_v1":
        raise PermissionError("T01 requires shared stage-only admission")
    expected_gpu = stage["request"] in ("t168_fit", "neural_fit", "prediction", "learned_blend")
    if spec["gpu"] != expected_gpu:
        raise PermissionError("stage device differs from the frozen workflow")
    # Admission precedes EVIDENCE creation, external reader construction and model work.
    reuse_disk_paths = _t168_recovery_paths(auth, stage)
    options = {"reuse_disk_paths": reuse_disk_paths} if reuse_disk_paths else {}
    with pool.acquire(binding["worker"], binding["stage"], cuda=expected_gpu, **options) as lease:
        EVIDENCE.mkdir(parents=True, exist_ok=True)
        if not (EVIDENCE / "authorization.snapshot.json").exists():
            _write(EVIDENCE / "authorization.snapshot.json", auth, exclusive=True)
        started = EVIDENCE / "stages" / f"{stage['id']}.started.json"
        if reuse_disk_paths:
            _t168_recovery_paths(auth, stage)
            started = started.with_name(f"t168_prepare.retry-{_sha(auth_path)[:16]}.started.json")
        started = _t168_gpu_retry_started(auth, stage, started)
        if started.exists(): raise PermissionError("interrupted stage needs provenance review before retry")
        snapshot = lease.health_snapshot()
        torch.set_num_threads(spec["request"]["cpu_threads"])
        backend = _configure_backend(_read(FREEZE)) if expected_gpu else None
        if stage["request"] == "t168_fit":
            _require_t168_gpu_runtime(auth)
        _write(started, {"stage": stage, "authorization_sha256": _sha(auth_path),
                         "preflight": snapshot, "backend": backend, "lease_id": lease.token}, exclusive=True)
        _ledger("stage_started", stage=stage["id"], lease=lease.token, pid=os.getpid())
        try:
            outputs = _execute_stage(stage, auth, lease)
            files = {path.relative_to(EVIDENCE).as_posix(): _sha(path, lease.check) for path in outputs}
            receipt = {"stage": stage, "freeze_sha256": _sha(FREEZE), "split_sha256": _sha(SPLIT),
                       "execution_source_sha256": amendment["execution_source_sha256"],
                       "durable_files_sha256": files, "lease_id": lease.token, "unix": time.time()}
            _write(EVIDENCE / "stages" / f"{stage['id']}.complete.json", receipt, exclusive=True)
            _ledger("durable_checkpoint", stage=stage["id"], files_sha256=files)
        except BaseException as error:
            message = f"{type(error).__name__}: {error}"
            _ledger("stage_failed", stage=stage["id"], error=message)
            error.__traceback__ = None
            raise RuntimeError(message) from None
        finally:
            gc.collect()
            if expected_gpu:
                torch.cuda.synchronize(); torch.cuda.empty_cache()
                lease.yield_gpu(quiesced=True)
    _ledger("resources_released", stage=stage["id"], lease=lease.token)
    return {"status": "STAGE_COMPLETE", "stage": stage["id"], "lease_released": True,
            "freeze_sha256": _sha(FREEZE), "u512_scored": False}

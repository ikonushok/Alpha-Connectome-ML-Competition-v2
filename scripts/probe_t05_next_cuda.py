"""Explicit synthetic CUDA check using the T05-next shared select lease."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from alpha_connectome import research_t05_next as t05


def fixture(output, candidate_sha):
    rng = np.random.default_rng(17205)
    ids = [-1, -2]
    shape = (len(ids), 20000, 2)
    a16 = rng.normal(0, 1.7, shape).astype(np.float32)
    rolling = rng.normal(0, 2.1, shape).astype(np.float32)
    mask = np.broadcast_to(np.arange(20000) >= 99, shape[:2]).copy()
    x1 = rolling.copy()
    x1[~mask] = 100
    weight = np.array([0.23, 0.77], dtype=np.float32)
    targets = (1 - weight) * a16.clip(-2, 2) + weight * rolling.clip(-2, 2)
    targets[~mask] = -100
    role = "selection122"
    cohort = output / role
    cohort.mkdir()
    t05.write_json(output / "binding.json", {"freeze_sha256": candidate_sha})
    values = dict(a16=a16, x1=x1, rolling=rolling, targets=targets, mask=mask)
    hashes = {}
    for name, array in values.items():
        path = cohort / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        hashes[name] = t05.file_hash(path)
    for source in t05.SOURCES:
        keys = (source, "targets", "mask") if source == "a16" else (source,)
        t05.write_json(cohort / f"{source}.complete.json", {
            "membership_sha256": t05.canonical_hash(ids), "freeze_sha256": candidate_sha,
            "source": source, "role": role, "device": "GPU",
            "files_sha256": {key: hashes[key] for key in keys},
        })
    return {"memberships": {role: ids}}, weight


def main():
    candidate = t05.DEFAULT_FREEZE
    freeze, _ = t05.inspect(candidate)
    candidate_sha = t05.file_hash(candidate)
    with TemporaryDirectory(prefix="t05-next-cuda-", dir=ROOT / ".venv") as tmp:
        output = Path(tmp)
        split, expected = fixture(output, candidate_sha)
        with t05.stage_lease(freeze, "select") as (lease, threads):
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                os.environ[name] = str(threads)
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            import lightgbm  # Match the Windows import order used by the runner.
            import torch
            import catboost
            del lightgbm, catboost
            torch.set_num_threads(threads)
            backend = dict(device_name=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                           cudnn=torch.backends.cudnn.version(),
                           compute_capability=list(torch.cuda.get_device_capability(0)))
            if any(value != freeze["gpu_backend"][key] for key, value in backend.items()):
                raise RuntimeError("probe CUDA backend differs from candidate")
            health = lease.check(force=True)
            t05.select_weights(output, split, lease)
            selection = t05.selection_seal(output)
            for weights in selection["weights"].values():
                np.testing.assert_array_equal(np.asarray(weights, dtype=np.float32), expected)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            torch.cuda.empty_cache()
            lease.yield_gpu(quiesced=True)
        if not lease.closed or lease.entry["status"] != "completed":
            raise RuntimeError("shared select lease did not close successfully")
    print(json.dumps({
        "verdict": "PASS", "candidate_sha256": candidate_sha,
        "probe_source_sha256": t05.file_hash(__file__),
        "recipe_sha256": freeze["recipe_sha256"], "backend": backend,
        "worker": lease.entry["worker_id"], "stage": "select", "lease_token": lease.token,
        "lease_closed": lease.closed, "lease_status": lease.entry["status"],
        "preflight": {key: health[key] for key in (
            "logical_cpus", "ram_available_bytes", "gpu_free_bytes", "gpu_total_bytes", "disk_free_bytes")},
        "synthetic_seed": 17205, "synthetic_sequences": 2, "processed_rows": 40000,
        "scored_rows": 39802, "weights": selection["weights"], "canonical_replay_atol": 1e-10,
        "peak_torch_allocated_bytes": peak, "real_data_read": False,
    }, allow_nan=False))


if __name__ == "__main__":
    main()

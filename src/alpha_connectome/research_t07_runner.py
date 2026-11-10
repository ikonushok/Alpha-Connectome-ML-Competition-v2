"""One MG14-R/A16 ridge-simplex contrast; separate, fail-closed leased stages.

Preparation never opens numerical targets or creates the run directory. Every
scientific stage requires a command bound to the executable freeze SHA. Source
predictions are reused; no model refit, external data path or CPU fit exists.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid

import numpy as np

from .metric import GlobalWeightedPearson
from .research_t05 import canonical_hash, file_hash
from .research_t07 import (
    ROOT, DRAFT, SCORER_CONTRACT, audit_memberships, bound_membership,
    owned_path, validate_prediction_contract,
)

POLICY = "configs/research_v2_stage_admission_v2.json"
POLICY_REVIEW = "configs/research_v2_stage_admission_v2.review.json"
FREEZE = "configs/research_v2_t07_blend_v1.freeze.json"
PREFLIGHT = "configs/research_v2_t07_blend_v1.preflight.r2.json"
OUTPUT = "artifacts/runs/research_v2/T07/ridge_simplex_v1"
REGISTRY = "artifacts/coordination/research_v2_queue_v3"
SOURCE_IDS = ("A16-GPU-R1", "T01-MG14-R")
NAMES = ("a16", "mg14", "t01_blend", "average", "candidate")
INITIAL_STAGES = ("selection_moments", "selection_solve_seal",
                  "evaluation_apply", "evaluation_score_seal")
U512_STAGES = ("u512_apply", "u512_score_seal")
STAGES = INITIAL_STAGES + U512_STAGES
KINDS = dict(zip(STAGES, ("preparation", "learned_blend", "inference", "scoring",
                          "inference", "scoring")))
GPU_STAGES = ("preflight", "selection_solve_seal", "evaluation_apply", "u512_apply")
MOMENT_FIELDS = ("weight", "mean_y", "mean_p", "yy", "pp", "yp")
U512_SHA = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def owned(relative):
    return owned_path(ROOT, relative)


def write(path, value):
    """Exclusive durable JSON; attempts and seals are never overwritten."""
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def ref(path):
    path = owned(path)
    return {"path": path.relative_to(ROOT).as_posix(), "sha256": file_hash(path)}


def verify_ref(value):
    path = owned(value["path"])
    if file_hash(path) != value["sha256"]:
        raise ValueError(f"binding changed: {value['path']}")
    return path


def verify_nested(value):
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            verify_ref(value)
        for item in value.values():
            verify_nested(item)
    elif isinstance(value, list):
        for item in value:
            verify_nested(item)


def recipe():
    return {
        "source_order": list(SOURCE_IDS), "targets": ["t0", "t1"],
        "fit_role": "selection122", "evaluation_role": "evaluation146",
        "objective": "w.T G w - 2 b.T w + lambda ||w-uniform||^2",
        "constraints": "w>=0; sum(w)=1", "ridge_factor": 1e-4,
        "ridge_floor": 1e-12, "support_order": [1, 2, 3],
        "negative_tolerance": 1e-10, "ties": "lower support bitmask",
        "moments": "CPU float64; one whole sequence in frozen order; no solve",
        "input": "float32 then clip [-2,2]; need_prediction; abs(clipped target)",
        "solver": "CUDA float64 equality-constrained KKT solve per support/target",
        "weights": "cast chosen solution to float32 once; seal before Evaluation",
        "prediction": "CUDA float32; a16*w[0] then add mg14*w[1]; clip [-2,2]",
        "legacy_comparator": "raw mg14*float32(alpha) + raw a16*float32(1-alpha); clip [-2,2]",
        "legacy_alpha": [0.7, 0.9], "average_weights": [[0.5, 0.5], [0.5, 0.5]],
        "gate": "mean > all four controls; t0/t1 >= mg14 and a16; undefined fails",
        "bootstrap": {"draws": 1000, "seed": 17, "percentiles": [2.5, 97.5],
                      "unit": "whole sequence", "use": "diagnostic only"},
        "device": "cuda:0", "cpu_fallback": False, "candidate_count": 1,
        "base_refit": False, "scaler": None, "new_seeds_or_folds": False,
        "post_gate_retune": False, "independent_holdout": False,
        "u512_selection": False,
    }


def implementation_paths():
    return ["scripts/run_t07.py", "src/alpha_connectome/research_t07_runner.py",
            "src/alpha_connectome/research_t07.py", "src/alpha_connectome/research_t05.py",
            "src/alpha_connectome/metric.py", "src/alpha_connectome/features.py",
            "src/alpha_connectome/research.py", "src/alpha_connectome/data.py",
            "src/alpha_connectome/paths.py", "src/alpha_connectome/research_parallel.py",
            "src/alpha_connectome/research_scale_resources.py",
            "src/alpha_connectome/research_scale_io.py"]


def normalized_receipt(source, role, ids):
    """Adapt the immutable T01 receipt; never mistake a draft label for proof."""
    item = source["prediction_receipts"][role]
    producer = read(verify_ref({"path": item["producer_receipt"],
                                "sha256": item["producer_receipt_sha256"]}))
    component = "a16" if source["id"] == SOURCE_IDS[0] else "mg14"
    if producer["seq_ix"] != ids:
        raise ValueError("producer ordered membership differs")
    for key, producer_key in (("gpu_prediction", component), ("targets", "targets"), ("mask", "mask")):
        verify_ref(item[key])
        if producer["files_sha256"][producer_key] != item[key]["sha256"]:
            raise ValueError("array is not bound by producer receipt")
    complete = read(verify_ref(item["stage_complete"]))
    auth = read(verify_ref(item["stage_authorization"]))
    preflight = read(verify_ref(item["stage_preflight"]))
    stage = complete["stage"]["id"]
    producer_freeze = source["artifact_binding_manifest_sha256"]
    if (complete["freeze_sha256"] != producer_freeze
            or auth["freeze_sha256"] != producer_freeze
            or preflight["freeze_sha256"] != producer_freeze
            or complete["stage"]["role"] != role
            or complete["files_sha256"].get(item["producer_receipt"]) != item["producer_receipt_sha256"]
            or complete["lease"] != item["gpu_lease"]
            or auth.get("run_permission") is not True
            or stage not in auth.get("authorized_stage_ids", [])
            or role not in auth.get("authorized_data_roles", [])
            or preflight.get("verdict") != "PASS"
            or preflight.get("lease_closed") is not True
            or preflight["backend"]["cuda"] != "12.8"):
        raise ValueError("producer stage authority/GPU chain differs")
    if (canonical_hash(source["model_binding"]) != source["model_binding_sha256"]
            or canonical_hash(source["inference_protocol_binding"]) != source["inference_protocol_sha256"]):
        raise ValueError("source model/protocol binding differs")
    value = {
        "status": "sealed", "role": role, "ordered_seq_ix": ids,
        "membership_sha256": canonical_hash(ids),
        "source_binding_sha256": source["model_binding_sha256"],
        "inference_protocol_sha256": source["inference_protocol_sha256"],
        "predictions_sha256": item["gpu_prediction"]["sha256"],
        "targets_sha256": item["targets"]["sha256"], "mask_sha256": item["mask"]["sha256"],
        "scorer_sha256": file_hash(owned("src/alpha_connectome/metric.py")),
        "prediction_shape": [len(ids), 20000, 2], "processed_rows": len(ids)*20000,
        "scored_rows": len(ids)*19901, "research_inference_device": "gpu",
        "cpu_fallback": False, "all_rows_update_state": True, "reset_at_seq_ix": True,
        "causal_current_and_past_only": True, "metric": SCORER_CONTRACT,
        "producer_receipt": item["producer_receipt"], "producer_gpu_lease": item["gpu_lease"],
        "adapter_scope": "reviewed producer chain; no new base-model inference/parity claim",
    }
    validate_prediction_contract(value, role=role, ids=ids,
        source_binding_sha256=source["model_binding_sha256"],
        inference_protocol_sha256=source["inference_protocol_sha256"],
        target_sha256=item["targets"]["sha256"], mask_sha256=item["mask"]["sha256"],
        scorer_sha256=value["scorer_sha256"])
    return value


def validate_policy(path=POLICY, review_path=POLICY_REVIEW):
    from .research_parallel import WorkerPool
    pool = WorkerPool(owned(path))  # Constructor is read-only.
    policy, review = pool.policy, read(owned(review_path))
    if (policy["registry_directory"] != REGISTRY
            or policy.get("implementation_sha256") != file_hash(owned(policy["implementation_path"]))
            or policy.get("execution_enabled") is not True
            or any(policy["scientific_permissions"].values())
            or review.get("verdict") not in ("PASS", "PASS_WITH_RISKS")
            or review.get("policy_sha256") != file_hash(owned(path))
            or review.get("implementation_sha256") != policy["implementation_sha256"]
            or review.get("grants_run_permission") is not False):
        raise PermissionError("current shared resource policy/review is not bound")
    for stage in ("preflight", *STAGES):
        worker = policy["workers"][f"T07_{stage}"]
        spec = worker["stages"][stage]
        if (worker["task_id"] != "T07" or worker["output_directory"] != OUTPUT
                or set(worker["stages"]) != {stage}
                or spec["gpu"] != (stage in GPU_STAGES)
                or spec["kind"] != KINDS.get(stage, "preparation")
                or spec["request"]["cpu_threads"] != 2):
            raise ValueError("T07 resource lane differs")
    return pool


def reconcile_policy():
    """Append a policy transition at an idle boundary using the existing lock."""
    from .research_parallel import WorkerPool, WorkerBusy
    new = validate_policy()
    predecessor = new.policy["predecessor"]
    old = WorkerPool(verify_ref(predecessor))
    if old.directory != new.directory or old.policy_sha256 != predecessor["canonical_sha256"]:
        raise ValueError("wrong shared registry predecessor")
    # Idempotence, including crash after authoritative journal write.
    try:
        state = new._state()
    except ValueError:
        state = None
    if state is not None:
        return {"status": "ALREADY_CURRENT", "canonical_policy_sha256": new.policy_sha256}
    with old._locked() as state:
        if any(not item["closed"] for item in state["leases"].values()):
            raise WorkerBusy("policy transition requires all common leases closed")
        state["events"].append({"event": "policy_rebound_append_only",
            "from_policy_sha256": old.policy_sha256, "to_policy_sha256": new.policy_sha256,
            "review_sha256": file_hash(owned(POLICY_REVIEW)),
            "reason": "T07 enrollment and current WorkerPool review; no scientific permission"})
        state["policy_sha256"] = new.policy_sha256
    return {"status": "RECONCILED_IDLE", "canonical_policy_sha256": new.policy_sha256}


def configure_cuda():
    # Preserve the repository's Windows DLL load order, without loading data.
    import lightgbm
    import torch
    del lightgbm
    if not torch.cuda.is_available():
        from .research_parallel import WorkerBusy
        raise WorkerBusy("CUDA unavailable; release all resources and return READY")
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("CUBLAS_WORKSPACE_CONFIG must be set before CUDA initialization")
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version,uuid",
        "--format=csv,noheader"], text=True).strip()
    return {
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("numpy", "torch", "lightgbm", "pyarrow")},
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "driver_uuid": driver, "deterministic_algorithms": True,
        "tf32": False, "cudnn_deterministic": True, "cudnn_benchmark": False,
        "cublas_workspace_config": ":4096:8", "fit_dtype": "float64",
        "inference_dtype": "float32", "cpu_fallback": False,
    }


def synthetic_cuda_probe():
    """Analytically known toy solves and full-sequence arithmetic, no real data."""
    import torch
    g = torch.eye(2, dtype=torch.float64, device="cuda:0").repeat(2, 1, 1)
    b = torch.tensor([[0.25, 0.75], [-1., 2.]], dtype=torch.float64, device="cuda:0")
    w, diagnostics = solve_simplex_cuda(g, b)
    expected = torch.tensor([[(.25+.00005)/1.0001, (.75+.00005)/1.0001], [0, 1]],
                            dtype=torch.float32, device="cuda:0")
    torch.testing.assert_close(w, expected, rtol=0, atol=1e-7)
    # Rank-deficient sources still have a unique uniform ridge solution.
    tied = torch.ones((2, 2, 2), dtype=torch.float64, device="cuda:0")
    uniform, _ = solve_simplex_cuda(tied, torch.ones((2, 2), dtype=torch.float64, device="cuda:0"))
    torch.testing.assert_close(uniform, torch.full_like(uniform, .5), rtol=0, atol=1e-7)
    a = torch.linspace(-4, 4, 40000, dtype=torch.float32, device="cuda:0").reshape(20000, 2)
    m = a.flip(0) * 0.37
    p = blend_cuda(a, m, w)
    reference = np.clip(np.clip(a.cpu().numpy(), -2, 2)*w.cpu().numpy()[:, 0]
                        + np.clip(m.cpu().numpy(), -2, 2)*w.cpu().numpy()[:, 1], -2, 2)
    np.testing.assert_array_equal(p.cpu().numpy(), reference)
    repeat, _ = solve_simplex_cuda(g, b)
    torch.testing.assert_close(w, repeat, rtol=0, atol=0)
    alpha = [.7, .9]
    legacy_w = torch.tensor([[1-x, x] for x in alpha], dtype=torch.float32, device="cuda:0")
    old = blend_cuda(a, m, legacy_w, legacy=True)
    legacy_reference = np.clip(m.cpu().numpy()*np.array(alpha, np.float32)
                               + a.cpu().numpy()*np.array([1-x for x in alpha], np.float32), -2, 2)
    np.testing.assert_array_equal(old.cpu().numpy(), legacy_reference)
    torch.cuda.synchronize()
    return {"status": "PASS", "checks": ["analytic interior solution", "boundary solution",
        "collinear sources", "bit-exact repeated CUDA solve", "20000-row float32 blend",
        "raw legacy comparator arithmetic"], "weights": w.cpu().tolist(),
        "diagnostics": diagnostics, "cuda_max_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_max_reserved_bytes": torch.cuda.max_memory_reserved(), "scientific_arrays_opened": False}


def preflight():
    """Actual host/backend probe and synthetic GPU checks under a shared lease."""
    pool = validate_policy()
    if owned(PREFLIGHT).exists():
        raise FileExistsError("retain prior preflight; explicitly revise path for a fresh freeze")
    with pool.acquire("T07_preflight", "preflight", cuda=True) as lease:
        backend = configure_cuda()
        before = lease.check(force=True)
        checks = synthetic_cuda_probe()
        after = lease.check(force=True)
        own = next(p for p in after["processes"] if p["pid"] == os.getpid())
        request = pool.policy["workers"]["T07_preflight"]["stages"]["preflight"]["request"]
        if (own.get("rss_bytes", 0) >= request["ram_bytes"]
                or checks["cuda_max_reserved_bytes"] >= request["vram_bytes"]):
            raise ValueError("synthetic implementation exceeds stage reservation estimate")
        result = {"status": "PASS", "utc": datetime.now(timezone.utc).isoformat(),
            "backend": backend, "before": before, "after": after, "synthetic_cuda": checks,
            "request": request, "policy": ref(POLICY), "review": ref(POLICY_REVIEW),
            "implementation": [ref(p) for p in implementation_paths()], "lease": lease.token,
            "scope": "host/backend and synthetic CUDA only; no scientific fit/inference/scoring",
            "fresh_atomic_admission_required_at_run": True}
    result["lease_closed"] = lease.closed
    write(owned(PREFLIGHT), result)
    return {k: result[k] for k in ("status", "utc", "lease", "lease_closed", "backend", "synthetic_cuda")}


def freeze_contract():
    """Deterministic executable payload derived from the immutable proposal."""
    draft = read(owned(DRAFT))
    if draft["freeze_preparation"]["scientific_proposal_sha256"] != "ee6213c4837130190420a133afa7e5c993ac239f10542aa82079ffb020d7855e":
        raise ValueError("wrong starting proposal")
    cohorts = {role: bound_membership(ROOT, value) for role, value in draft["cohorts"].items()}
    sources = [deepcopy(next(s for s in draft["sources"] if s["id"] == name)) for name in SOURCE_IDS]
    # Complete the already declared U512 byte/provenance binding; values stay closed.
    producer_root = "artifacts/runs/research_v2/T01/refit_v2/r3_sharded"
    complete = ref(producer_root + "/stages/u512.complete.json")
    u512_complete = read(verify_ref(complete))
    for source, name in zip(sources, ("a16", "mg14")):
        source["prediction_receipts"]["u512"] = {
            "producer_receipt": producer_root + "/predictions/u512.json",
            "producer_receipt_sha256": file_hash(owned(producer_root + "/predictions/u512.json")),
            "gpu_prediction": ref(producer_root + f"/predictions/u512.{name}.npy"),
            "targets": ref(producer_root + "/predictions/u512.targets.npy"),
            "mask": ref(producer_root + "/predictions/u512.mask.npy"),
            "stage_complete": complete,
            "stage_authorization": ref(producer_root + "/dispatch/u512.authorization.json"),
            "stage_preflight": ref(producer_root + "/dispatch/u512.preflight.json"),
            "gpu_lease": u512_complete["lease"],
        }
    receipts = {s["id"]: {role: normalized_receipt(s, role, ids) for role, ids in cohorts.items()}
                for s in sources}
    inputs = {}
    for role in cohorts:
        first, second = (s["prediction_receipts"][role] for s in sources)
        inputs[role] = {"a16": first["gpu_prediction"], "mg14": second["gpu_prediction"],
                        "targets": first["targets"], "mask": first["mask"]}
        if role != "selection122":
            inputs[role]["t01_blend"] = ref(producer_root + f"/predictions/{role}.blend.npy")
    pre = read(owned(PREFLIGHT))
    if pre.get("status") != "PASS" or pre.get("lease_closed") is not True:
        raise PermissionError("actual preflight must pass before executable freeze")
    if pre["implementation"] != [ref(p) for p in implementation_paths()]:
        raise ValueError("implementation changed since CUDA preflight")
    validate_policy()
    return {
        "proposal": ref(DRAFT), "proposal_sha256_recorded": draft["freeze_preparation"]["scientific_proposal_sha256"],
        "recipe": recipe(), "proposal_recipe": draft["recipe_proposal"],
        "cohorts": draft["cohorts"], "memberships": cohorts,
        "cohort_counts_q1_q4": draft["cohort_counts_q1_q4"],
        "membership_freeze": "exact inherited ordered lists; no draw, new seed or reassignment",
        "sources": sources, "receipts": receipts, "inputs": inputs,
        "comparison": draft["comparison"], "scorer": ref("src/alpha_connectome/metric.py"),
        "fixed_comparator_selection": draft["recipe_proposal"]["fixed_comparator"]["selection_seal"],
        "implementation": [ref(p) for p in implementation_paths()],
        "policy": ref(POLICY), "policy_review": ref(POLICY_REVIEW), "preflight": ref(PREFLIGHT),
        "backend": pre["backend"], "output_root": OUTPUT, "stages": list(STAGES),
        "initial_run_scope": list(INITIAL_STAGES), "u512_requires_separate_transaction": True,
        "no_run_permission_in_freeze": True, "budget": "open; current-stage reservations only",
        "targets_value_validation": "within separately authorized role; nonfinite values fail before fit/score",
        "recovery": "new attempt under identical freeze; completed seals reused; no automatic deletion",
        "honesty": "Selection/Evaluation/U512 reused development; no independent holdout claim",
    }


def solve_simplex_cuda(gram, linear):
    """Fixed K=2 active-set enumeration. All coefficient algebra stays on CUDA."""
    import torch
    if (not gram.is_cuda or not linear.is_cuda or gram.dtype != torch.float64
            or linear.dtype != torch.float64 or gram.shape != (2, 2, 2)
            or linear.shape != (2, 2) or not bool(torch.isfinite(gram).all())
            or not bool(torch.isfinite(linear).all())):
        raise ValueError("finite CUDA float64 moments for two targets/two sources required")
    results, diagnostics = [], []
    for target in range(2):
        g, b = gram[target], linear[target]
        ridge = 1e-4 * torch.maximum(torch.trace(g)/2, g.new_tensor(1e-12))
        u = torch.full((2,), 0.5, dtype=g.dtype, device=g.device)
        h, q = g + ridge*torch.eye(2, dtype=g.dtype, device=g.device), b + ridge*u
        best, best_objective, support = None, None, None
        for bitmask in (1, 2, 3):
            indices = [i for i in range(2) if bitmask & (1 << i)]
            ix = torch.tensor(indices, dtype=torch.long, device=g.device)
            count = len(indices)
            kkt = torch.zeros((count+1, count+1), dtype=g.dtype, device=g.device)
            kkt[:count, :count] = h[ix[:, None], ix[None, :]]
            kkt[:count, count] = 1
            kkt[count, :count] = 1
            rhs = torch.cat((q[ix], g.new_ones(1)))
            solution = torch.linalg.solve(kkt, rhs)[:count]
            if not bool(torch.isfinite(solution).all()):
                raise ValueError("nonfinite CUDA solve")
            if bool((solution < -1e-10).any()):
                continue
            solution = solution.clamp_min(0)
            solution = solution / solution.sum()
            w = torch.zeros(2, dtype=g.dtype, device=g.device)
            w[ix] = solution
            objective = w @ g @ w - 2*(b @ w) + ridge*((w-u)**2).sum()
            if best is None or bool(objective < best_objective):
                best, best_objective, support = w, objective, bitmask
        if best is None:
            raise ValueError("no feasible simplex support")
        results.append(best.float())
        diagnostics.append({"support": support, "ridge": ridge.item(),
                            "objective": best_objective.item()})
    return torch.stack(results), diagnostics  # [target, source]


def blend_cuda(a16, mg14, weights, *, legacy=False):
    import torch
    if (not a16.is_cuda or not mg14.is_cuda or not weights.is_cuda
            or a16.dtype != torch.float32 or mg14.dtype != torch.float32
            or weights.dtype != torch.float32 or weights.shape != (2, 2)):
        raise ValueError("CUDA float32 arrays/weights required for inference")
    if legacy:
        return (mg14*weights[:, 1] + a16*weights[:, 0]).clamp(-2, 2)
    left = a16.clamp(-2, 2)*weights[:, 0]
    right = mg14.clamp(-2, 2)*weights[:, 1]
    return (left + right).clamp(-2, 2)


def sequence_moments(a16, mg14, targets, mask):
    """Preparation only: sufficient statistics, never fitted coefficients."""
    if (mask.dtype != np.bool_ or targets.shape != a16.shape or mg14.shape != a16.shape
            or a16.shape != (len(mask), 2)):
        raise ValueError("unaligned sequence")
    if not all(np.isfinite(x).all() for x in (a16, mg14, targets)):
        raise ValueError("nonfinite source/target")
    y = np.clip(np.asarray(targets, np.float32)[mask], -2, 2).astype(np.float64)
    p = np.stack([np.clip(np.asarray(x, np.float32)[mask], -2, 2) for x in (a16, mg14)], -1).astype(np.float64)
    weight = np.abs(y)
    gram = np.empty((2, 2, 2), np.float64)
    linear = np.empty((2, 2), np.float64)
    for target in range(2):
        wp = weight[:, target, None] * p[:, target]
        gram[target] = p[:, target].T @ wp
        linear[target] = wp.T @ y[:, target]
    return gram, linear, weight.sum(0)


def evaluation_gate(metrics):
    if set(metrics) != set(NAMES):
        raise ValueError("all four fixed controls and the single candidate required")
    if any(value.get("undefined_targets") or not all(np.isfinite(value[k])
            for k in ("wp_t0", "wp_t1", "wp")) for value in metrics.values()):
        return False
    c = metrics["candidate"]
    return (all(c["wp"] > metrics[name]["wp"] for name in NAMES[:-1])
            and all(c[key] >= metrics[name][key] for name in ("a16", "mg14")
                    for key in ("wp_t0", "wp_t1")))


@contextmanager
def arrays(contract, role, names):
    """Open only the role/names requested after its stage authority/barrier."""
    with ExitStack() as stack:
        result = {}
        count = len(contract["memberships"][role])
        for name in names:
            path = verify_ref(contract["inputs"][role][name])
            value = np.load(path, mmap_mode="r", allow_pickle=False)
            stack.callback(value._mmap.close)
            shape = (count, 20000) if name == "mask" else (count, 20000, 2)
            dtype = np.dtype(bool if name == "mask" else np.float32)
            if value.shape != shape or value.dtype != dtype:
                raise ValueError("input shape/dtype differs: " + name)
            result[name] = value
        yield result


def check_mask(mask):
    if mask.dtype != np.bool_ or mask.shape != (20000,) or mask[:99].any() or not mask[99:].all():
        raise ValueError("mask must score exactly rows 99..19999")


def ledger_records(output):
    path = output / "ledger.jsonl"
    records, prior = [], "0"*64
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            digest = record.pop("sha256")
            if canonical_hash(record) != digest or record["previous"] != prior:
                raise ValueError("T07 ledger chain changed")
            prior = digest
            records.append({**record, "sha256": digest})
    return records


def ledger(output, event, **details):
    path = output / "ledger.jsonl"
    records = ledger_records(output)
    prior = records[-1]["sha256"] if records else "0"*64
    record = {"event": event, "utc": datetime.now(timezone.utc).isoformat(),
              "previous": prior, **details}
    record["sha256"] = canonical_hash(record)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def completed(output, stage, freeze_sha):
    path = output / f"{stage}.complete.json"
    sealed = [record["seal"] for record in ledger_records(output)
              if record["event"] == "stage_outputs_sealed" and record["seal"]["stage"] == stage]
    if len(sealed) > 1:
        raise ValueError("duplicate scientific stage seals")
    if not path.exists() and not sealed:
        return None
    value = read(path) if path.exists() else sealed[0]
    if not sealed or value != sealed[0]:
        raise ValueError("completion seal differs from append-only ledger")
    if value["freeze_sha256"] != freeze_sha or value["stage"] != stage:
        raise ValueError("stage seal freeze differs")
    verify_nested(value["outputs"])
    return value


def prerequisite(output, stage, freeze_sha):
    index = STAGES.index(stage)
    if index and not completed(output, STAGES[index-1], freeze_sha):
        raise PermissionError("previous stage has no verified completion seal")
    if stage in U512_STAGES:
        seal = completed(output, "evaluation_score_seal", freeze_sha)
        result = read(verify_ref(seal["outputs"]["result"]))
        if result.get("gate_pass") is not True:
            raise PermissionError("negative Evaluation gate; U512 remains closed")


def inspect_freeze(path=FREEZE):
    freeze = read(owned(path))
    c = freeze["contract"]
    if (freeze.get("schema") != "research_v2_t07_executable_v1"
            or freeze.get("status") != "FROZEN" or c["recipe"] != recipe()
            or freeze["contract_sha256"] != canonical_hash(c)
            or c["output_root"] != OUTPUT):
        raise ValueError("unsupported/unsealed T07 executable freeze")
    verify_nested(c)
    installed = {name: importlib.metadata.version(name) for name in c["backend"]["versions"]}
    if installed != c["backend"]["versions"] or platform.python_version() != c["backend"]["python"]:
        raise ValueError("frozen Python/library versions changed")
    if c["comparison"]["metric"] != SCORER_CONTRACT:
        raise ValueError("comparison metric differs")
    cohorts = {role: bound_membership(ROOT, item) for role, item in c["cohorts"].items()}
    if cohorts != c["memberships"] or canonical_hash(cohorts["u512"]) != U512_SHA:
        raise ValueError("exact membership changed")
    used = {s["id"]: {name: bound_membership(ROOT, item) for name, item in s["consumed_memberships"].items()}
            for s in c["sources"]}
    if not audit_memberships(cohorts, used)["structurally_clean"]:
        raise ValueError("fit/tune/evaluation overlap")
    if tuple(s["id"] for s in c["sources"]) != SOURCE_IDS:
        raise ValueError("wrong sources")
    for source in c["sources"]:
        for role in cohorts:
            if normalized_receipt(source, role, cohorts[role]) != c["receipts"][source["id"]][role]:
                raise ValueError("normalized receipt changed")
    for role in cohorts:
        for source, component in zip(c["sources"], ("a16", "mg14")):
            item = source["prediction_receipts"][role]
            if (c["inputs"][role][component] != item["gpu_prediction"]
                    or c["inputs"][role]["targets"] != item["targets"]
                    or c["inputs"][role]["mask"] != item["mask"]):
                raise ValueError("source/target/mask mapping differs")
    pool = validate_policy()
    if c["policy"] != ref(POLICY) or c["policy_review"] != ref(POLICY_REVIEW):
        raise ValueError("resource policy changed")
    if read(verify_ref(c["preflight"])).get("status") != "PASS":
        raise PermissionError("real preflight absent")
    for name in ("leakage_reproducibility", "validation"):
        review = freeze["reviews"][name]
        if (review["contract_sha256"] != freeze["contract_sha256"]
                or review["verdict"] not in ("PASS", "PASS_WITH_RISKS")
                or review["grants_run_permission"] is not False):
            raise PermissionError("execution review missing")
    return freeze, pool


def authority(freeze, freeze_sha, auth, stage):
    if (stage not in STAGES or auth.get("schema") != "research_v2_t07_authorization_v1"
            or auth.get("freeze_sha256") != freeze_sha or auth.get("status") != "authorized"
            or stage not in auth.get("stages", []) or not auth.get("user_command")):
        raise PermissionError("explicit authorization for exact frozen SHA/stage required")
    required = {
        "selection_moments": ("selection_targets", "selection_moments"),
        "selection_solve_seal": ("gpu_fit",),
        "evaluation_apply": ("gpu_inference",),
        "evaluation_score_seal": ("evaluation_targets", "evaluation_scoring"),
        "u512_apply": ("u512", "gpu_inference"),
        "u512_score_seal": ("u512", "u512_targets", "u512_scoring"),
    }[stage]
    if any(auth.get("permissions", {}).get(key) is not True for key in required):
        raise PermissionError("stage scientific permission missing")
    if stage in U512_STAGES:
        binding = auth.get("u512_transaction", {})
        if (binding.get("comparison_sha256") != canonical_hash(freeze["contract"]["comparison"])
                or binding.get("membership_sha256") != U512_SHA):
            raise PermissionError("separate exact U512 transaction required")


def selection_moments(c, attempt, lease):
    total_g, total_b, total_w = np.zeros((2, 2, 2)), np.zeros((2, 2)), np.zeros(2)
    with arrays(c, "selection122", ("a16", "mg14", "targets", "mask")) as saved:
        for i in range(len(c["memberships"]["selection122"])):
            lease.check()
            check_mask(saved["mask"][i])
            g, b, w = sequence_moments(saved["a16"][i], saved["mg14"][i], saved["targets"][i], saved["mask"][i])
            total_g += g
            total_b += b
            total_w += w
    if not np.isfinite(total_w).all() or (total_w < 1e-8).any():
        raise ValueError("undefined Selection moments")
    path = attempt / "moments.npz"
    np.savez(path, gram=total_g/total_w[:, None, None], linear=total_b/total_w[:, None],
             weight=total_w, seq_ix=np.asarray(c["memberships"]["selection122"], np.int64))
    return {"moments": ref(path)}


def selection_solve(c, output, attempt, lease, freeze_sha):
    import torch
    prior = completed(output, "selection_moments", freeze_sha)
    with np.load(verify_ref(prior["outputs"]["moments"]), allow_pickle=False) as moments:
        if moments["seq_ix"].tolist() != c["memberships"]["selection122"]:
            raise ValueError("selection moment membership changed")
        gram = torch.tensor(moments["gram"], dtype=torch.float64, device="cuda:0")
        linear = torch.tensor(moments["linear"], dtype=torch.float64, device="cuda:0")
    weights, diagnostic = solve_simplex_cuda(gram, linear)
    path = attempt / "selection.json"
    write(path, {"weights_target_source_float32": weights.cpu().tolist(),
        "weights_bytes_sha256": hashlib.sha256(weights.cpu().numpy().tobytes()).hexdigest(),
        "diagnostics": diagnostic, "recipe_sha256": canonical_hash(c["recipe"]),
        "source_order": list(SOURCE_IDS), "moments": prior["outputs"]["moments"],
        "selection_inputs": c["inputs"]["selection122"], "evaluation_opened": False,
        "freeze_sha256": freeze_sha, "device": "cuda:0"})
    lease.check()
    return {"selection": ref(path)}


def selected_weights(output, freeze_sha):
    seal = completed(output, "selection_solve_seal", freeze_sha)
    if not seal:
        raise PermissionError("weights must be sealed before evaluation")
    selected = read(verify_ref(seal["outputs"]["selection"]))
    weights = np.asarray(selected["weights_target_source_float32"], np.float32)
    if (weights.shape != (2, 2) or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.allclose(weights.sum(1), 1, rtol=0, atol=1e-7)
            or selected["recipe_sha256"] != canonical_hash(recipe())
            or hashlib.sha256(weights.tobytes()).hexdigest() != selected["weights_bytes_sha256"]):
        raise ValueError("invalid immutable selection weights")
    return weights, seal["outputs"]["selection"]


def apply(c, output, attempt, lease, freeze_sha, role):
    import torch
    weights, selection = selected_weights(output, freeze_sha)
    count = len(c["memberships"][role])
    paths = {name: attempt / f"{name}.npy" for name in ("candidate", "average", "t01_blend")}
    with ExitStack() as stack, torch.inference_mode():
        saved_outputs = {}
        for name, path in paths.items():
            value = np.lib.format.open_memmap(path, "w+", np.float32, (count, 20000, 2))
            stack.callback(value._mmap.close)
            saved_outputs[name] = value
        w = torch.tensor(weights, device="cuda:0")
        average = torch.full((2, 2), 0.5, dtype=torch.float32, device="cuda:0")
        alpha = recipe()["legacy_alpha"]
        legacy = torch.tensor([[1-a, a] for a in alpha], dtype=torch.float32, device="cuda:0")
        # No Evaluation/U512 targets are opened during inference.
        with arrays(c, role, ("a16", "mg14")) as saved:
            for i in range(count):
                lease.check()
                if not all(np.isfinite(saved[name][i]).all() for name in ("a16", "mg14")):
                    raise ValueError("nonfinite source prediction")
                a, m = (torch.tensor(np.asarray(saved[name][i]), device="cuda:0") for name in ("a16", "mg14"))
                for name, weight in (("candidate", w), ("average", average), ("t01_blend", legacy)):
                    saved_outputs[name][i] = blend_cuda(a, m, weight, legacy=name == "t01_blend").cpu().numpy()
        for value in saved_outputs.values():
            value.flush()
    # Fixed T01 comparator must reproduce the producer's exact float32 bytes.
    if file_hash(paths["t01_blend"]) != c["inputs"][role]["t01_blend"]["sha256"]:
        raise ValueError("fixed legacy comparator differs from producer GPU output")
    return {**{name: ref(path) for name, path in paths.items()}, "selection": selection}


def score(c, output, attempt, lease, freeze_sha, role):
    # Reuse the canonical whole-sequence bootstrap, with the established DLL order.
    import lightgbm
    from .research import bootstrap_scores
    del lightgbm
    prior_stage = "evaluation_apply" if role == "evaluation146" else "u512_apply"
    prior = completed(output, prior_stage, freeze_sha)
    metrics = {name: GlobalWeightedPearson() for name in NAMES}
    ids = c["memberships"][role]
    moments = {name: np.empty((len(ids), 6, 2), np.float64) for name in NAMES}
    with arrays(c, role, ("a16", "mg14", "targets", "mask")) as saved, ExitStack() as stack:
        pred = {}
        for name in ("candidate", "average", "t01_blend"):
            value = np.load(verify_ref(prior["outputs"][name]), mmap_mode="r", allow_pickle=False)
            stack.callback(value._mmap.close)
            if value.shape != (len(ids), 20000, 2) or value.dtype != np.float32:
                raise ValueError("invalid prediction output")
            pred[name] = value
        for i in range(len(ids)):
            lease.check()
            y, mask = saved["targets"][i], saved["mask"][i]
            check_mask(mask)
            if not np.isfinite(y).all():
                raise ValueError("nonfinite evaluation target")
            for name in NAMES:
                p = (saved if name in ("a16", "mg14") else pred)[name][i]
                metrics[name].update(y, p, mask)
                one = GlobalWeightedPearson()
                one.update(y, p, mask)
                moments[name][i] = np.stack([getattr(one, k) for k in MOMENT_FIELDS])
    results = {name: value.result() for name, value in metrics.items()}
    if any(value["rows"] != len(ids)*19901 for value in results.values()):
        raise ValueError("scored row count differs")
    indices = np.random.default_rng(17).integers(0, len(ids), (1000, len(ids)))
    intervals = {}
    # Undefined metrics close the gate; do not manufacture confidence intervals.
    if not any(value["undefined_targets"] for value in results.values()):
        candidate_samples = bootstrap_scores(moments["candidate"], indices)
        for name in NAMES[:-1]:
            lease.check()
            delta = candidate_samples - bootstrap_scores(moments[name], indices)
            intervals[name] = {"t0_t1": np.quantile(delta, [.025, .975], axis=0).tolist(),
                               "mean": np.quantile(delta.mean(1), [.025, .975]).tolist()}
    np.savez(attempt / "moments.npz", seq_ix=np.asarray(ids, np.int64), **moments)
    gate_pass = evaluation_gate(results) if role == "evaluation146" else None
    value = {"status": "STOPPED_BY_GATE" if gate_pass is False else "COMPLETE",
        "role": role, "membership_sha256": canonical_hash(ids), "metrics": results,
        "delta": {name: {k: results["candidate"][k]-results[name][k] for k in ("wp_t0", "wp_t1", "wp")}
                  for name in NAMES[:-1]}, "paired_ci95": intervals,
        "gate_pass": gate_pass, "selection": prior["outputs"]["selection"],
        "freeze_sha256": freeze_sha, "comparison_sha256": canonical_hash(c["comparison"]),
        "development_reused": True, "independent_holdout_claim": False,
        "u512_opened": role == "u512", "post_gate_retune": False,
        "report_table_changed": False, "submission_authorized": False}
    if role == "u512" and not np.isclose(results["a16"]["wp"], c["comparison"]["control_metric"], rtol=0, atol=1e-12):
        raise ValueError("frozen U512 control metric did not replay")
    write(attempt / "result.json", value)
    return {"result": ref(attempt / "result.json"), "moments": ref(attempt / "moments.npz")}


def run(stage, freeze_path, authorization_path):
    # Permission is checked before reading scientific arrays or creating output.
    freeze_sha = file_hash(owned(freeze_path))
    freeze, auth = read(owned(freeze_path)), read(owned(authorization_path))
    authority(freeze, freeze_sha, auth, stage)
    freeze, pool = inspect_freeze(freeze_path)
    c, output = freeze["contract"], owned(OUTPUT)
    existing = completed(output, stage, freeze_sha)
    if existing and (output / f"{stage}.complete.json").exists():
        return {"status": "ALREADY_COMPLETE", "stage": stage}
    prerequisite(output, stage, freeze_sha)
    if stage in U512_STAGES:
        for key, prior in (("selection_seal_sha256", "selection_solve_seal"),
                           ("evaluation_gate_seal_sha256", "evaluation_score_seal")):
            if auth["u512_transaction"].get(key) != file_hash(output / f"{prior}.complete.json"):
                raise PermissionError("U512 transaction does not bind this selection/gate")
    with pool.acquire(f"T07_{stage}", stage, cuda=stage in GPU_STAGES) as lease:
        # Duplicate/dependency checks again under the common task-exclusive lease.
        existing = completed(output, stage, freeze_sha)
        if existing:
            marker = output / f"{stage}.complete.json"
            if not marker.exists():
                write(marker, existing)
                ledger(output, "completion_marker_recovered", stage=stage, lease=lease.token)
            return {"status": "ALREADY_COMPLETE", "stage": stage}
        prerequisite(output, stage, freeze_sha)
        if stage in GPU_STAGES and configure_cuda() != c["backend"]:
            raise ValueError("frozen CUDA backend/determinism changed")
        output.mkdir(parents=True, exist_ok=True)
        binding = output / "freeze.json"
        if binding.exists():
            if file_hash(binding) != freeze_sha:
                raise ValueError("evidence belongs to another freeze")
        else:
            with binding.open("xb") as stream:
                stream.write(owned(freeze_path).read_bytes())
                stream.flush()
                os.fsync(stream.fileno())
        attempt = output / (stage + "." + uuid.uuid4().hex)
        attempt.mkdir()
        write(attempt / "authorization.json", auth)
        ledger(output, "stage_admitted", stage=stage, lease=lease.token,
               freeze_sha256=freeze_sha, attempt=attempt.name,
               authorization_sha256=file_hash(owned(authorization_path)))
        try:
            write(attempt / "preflight.json", {"snapshot": lease.check(force=True),
                "request": pool.policy["workers"][f"T07_{stage}"]["stages"][stage]["request"],
                "lease": lease.token, "freeze_sha256": freeze_sha})
            if stage == "selection_moments":
                outputs = selection_moments(c, attempt, lease)
            elif stage == "selection_solve_seal":
                outputs = selection_solve(c, output, attempt, lease, freeze_sha)
            elif stage.endswith("apply"):
                outputs = apply(c, output, attempt, lease, freeze_sha,
                                "u512" if stage.startswith("u512") else "evaluation146")
            else:
                outputs = score(c, output, attempt, lease, freeze_sha,
                                "u512" if stage.startswith("u512") else "evaluation146")
            if stage in GPU_STAGES:
                import torch
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            seal = {"stage": stage, "freeze_sha256": freeze_sha,
                    "lease": lease.token, "attempt": attempt.name, "outputs": outputs}
            # Journal publication precedes the marker. A crash between them can
            # restore the marker from verified outputs without repeating fit.
            ledger(output, "stage_outputs_sealed", seal=seal)
            write(output / f"{stage}.complete.json", seal)
            ledger(output, "stage_completed", stage=stage, lease=lease.token, outputs=outputs)
        except BaseException as error:
            ledger(output, "technical_failure", stage=stage, lease=lease.token,
                   error=repr(error), retry_scope="identical recipe/stage only")
            raise
    ledger(output, "resources_released", stage=stage, lease=lease.token)
    return {"status": "COMPLETE", "stage": stage, "outputs": outputs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "preflight", "reconcile-admission", *STAGES))
    parser.add_argument("--freeze", default=FREEZE)
    parser.add_argument("--authorization")
    args = parser.parse_args(argv)
    if args.stage == "inspect":
        freeze, _ = inspect_freeze(args.freeze)
        result = {"status": "FROZEN_AWAITING_EXACT_RUN_PERMISSION",
            "freeze_sha256": file_hash(owned(args.freeze)), "contract_sha256": freeze["contract_sha256"],
            "counts": {k: len(v) for k, v in freeze["contract"]["memberships"].items()},
            "array_values_opened": False}
    elif args.stage == "reconcile-admission":
        result = reconcile_policy()
    elif args.stage == "preflight":
        result = preflight()
    else:
        if not args.authorization:
            parser.error("--authorization required; no implicit run permission")
        from .research_parallel import WorkerBusy
        try:
            result = run(args.stage, args.freeze, args.authorization)
        except WorkerBusy as error:
            print(json.dumps({"status": "READY", "stage": args.stage,
                "reason": str(error), "cpu_fallback": False}))
            sys.exit(75)
    print(json.dumps(result, ensure_ascii=False, indent=2))

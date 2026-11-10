"""Stream the single frozen E10_s17 transfer on Base6144."""
from __future__ import annotations

from contextlib import closing
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess

import numpy as np

from .data import SEQUENCE_LENGTH, WARMUP_STEPS
from .features import FEATURE_NAMES, TARGET_NAMES
from .research import ROOT, canonical_hash, file_hash, write_json

SCIENCE = ROOT / "configs/research_v2_e10_s17_base6144.freeze.json"
EXECUTION = ROOT / "configs/research_v2_e10_s17_base6144.execution.freeze.json"
BASE = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101"
PRIOR = ROOT / "artifacts/runs/research_v2/T01"
EVIDENCE = PRIOR / "e10_s17_base6144"
CALIBRATION = PRIOR / "a16_gpu_u512_calibration_20261106/freeze.snapshot.json"
FIT_PERMISSIONS = {
    "fit": True, "fit_scaler": True, "fit_source_read": True,
    "evaluation146": False, "u512": False, "submission": False,
}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(path):
    path = (ROOT / path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("binding leaves the workspace")
    return path


def _verify_files(hashes):
    for path, digest in hashes.items():
        if file_hash(_local(path)) != digest:
            raise ValueError(f"frozen source changed: {path}")


def _payload(path, schema):
    record = _read(path)
    claimed = record.pop("payload_sha256")
    if record.get("schema") != schema or claimed != canonical_hash(record):
        raise ValueError(f"invalid payload: {path.name}")
    return record


def _orders(recipe, count):
    width = recipe["batch_sequences"]
    order = recipe["batch_order"]
    starts = np.arange(0, count, width)
    rng = np.random.Generator(np.random.PCG64(order["seed"]))
    expected = [rng.permutation(starts).tolist() for _ in range(recipe["epochs"])]
    frozen = order["epoch_batch_start_offsets"]
    if (count % width or frozen != expected or canonical_hash(frozen) != order["sha256"]
            or order["batches_per_epoch"] != len(starts)
            or recipe["optimizer_steps"] != len(starts) * recipe["epochs"]
            * math.ceil(SEQUENCE_LENGTH / recipe["tbptt_rows"])):
        raise ValueError("batch/step order differs from the freeze")
    return frozen


def verify_science():
    """Check only repository metadata and sealed local artifacts."""
    from .research_scale_io import SOURCE_INDEX

    science = _payload(SCIENCE, "research_v2_e10_s17_base6144_freeze_v1")
    _verify_files(science["sources_sha256"])
    if (science["status"] != "scientific_protocol_fixed_execution_hold"
            or any(science["permissions"].values())):
        raise ValueError("scientific freeze must grant no execution permission")
    data = science["data"]
    if (data["sequence_length"] != SEQUENCE_LENGTH or data["warmup_steps"] != WARMUP_STEPS
            or len(FEATURE_NAMES) != 112 or TARGET_NAMES != ("t0", "t1")):
        raise ValueError("data/feature contract changed")
    base = _read(BASE / "split.json")["memberships"]["base"]
    if _read(BASE / "base_meta/G.json")["train_ids"] != base:
        raise ValueError("G Fit order does not match Base")
    evaluation = _read(PRIOR / "candidate_freeze_20261106/memberships.candidate.json")["evaluation"]
    u512 = _read(ROOT / "configs/universal_compare_u512.json")
    roles = {"fit": base, "evaluation146": evaluation["ordered_seq_ix"], "u512": u512["ordered_seq_ix"]}
    census = _read(SOURCE_INDEX)["census"]
    source = dict(census)
    binding = data["source_identity_from_sealed_evaluation"]
    if len(source) != binding["row_groups"] or sorted(source.values()) != list(range(len(source))):
        raise ValueError("source census differs from the frozen dimensions")
    row_groups = {}
    seen = set()
    for role, ids in roles.items():
        expected = data["roles"][role]
        groups = [source[seq] for seq in ids]
        if (len(ids) != expected["count"] or len(ids) != len(set(ids)) or seen.intersection(ids)
                or canonical_hash(ids) != expected["ordered_seq_ix_sha256"]
                or canonical_hash(groups) != expected["ordered_row_groups_sha256"]):
            raise ValueError(f"frozen membership or row groups changed: {role}")
        row_groups[role] = groups
        seen.update(ids)
    if (row_groups["evaluation146"] != evaluation["ordered_row_groups"]
            or evaluation["scored_rows"] != len(roles["evaluation146"]) * (SEQUENCE_LENGTH - WARMUP_STEPS)):
        raise ValueError("Evaluation146 mask or row groups changed")
    archive = science["comparison"]["A16"]["evaluation146"]
    _verify_files({archive["metrics_path"]: archive["metrics_sha256"],
                   archive["predictions_path"]: archive["predictions_sha256"]})
    metrics = _read(_local(archive["metrics_path"]))
    if (archive["membership_sha256"] != evaluation["membership_sha256"]
            or metrics["membership_sha256"] != archive["membership_sha256"]
            or metrics["predictions_sha256"] != archive["predictions_sha256"]
            or metrics["rows"] != evaluation["scored_rows"]
            or metrics["wp"] != archive["wp_mean"]):
        raise ValueError("archived A16 control is not the frozen Evaluation146 control")
    orders = _orders(science["fit_recipe"], len(base))
    return science, base, row_groups["fit"], orders, {**binding, "census_sha256": canonical_hash(census)}


def _verify_execution():
    frozen = _payload(EXECUTION, "research_v2_e10_s17_base6144_execution_v1")
    if (frozen["status"] != "fit_implementation_verified_awaiting_user"
            or frozen["scientific_freeze_sha256"] != file_hash(SCIENCE)
            or any(frozen["permissions"].values())):
        raise ValueError("execution binding does not match the scientific freeze")
    _verify_files(frozen["sources_sha256"])
    _verify_files(_read(CALIBRATION)["model"]["artifact_sha256"])
    return frozen


def inspect():
    execution = _verify_execution()
    science, ids, _, orders, _ = verify_science()
    return {
        "status": execution["status"], "execution_freeze_sha256": file_hash(EXECUTION),
        "fit_sequences": len(ids), "epochs": len(orders), "batches_per_epoch": len(orders[0]),
        "optimizer_steps": science["fit_recipe"]["optimizer_steps"],
        "permissions_granted_by_freeze": False,
        "evaluation146_execution_included": False, "u512_execution_included": False,
    }


def configure_cuda(expected):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the frozen E10_s17 recipe")
    drivers = set(subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        check=True, capture_output=True, text=True, timeout=10,
    ).stdout.split())
    torch.cuda.set_device(expected["device"])
    actual = {
        "device": str(torch.device(expected["device"])), "name": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__, "pyarrow": importlib.metadata.version("pyarrow"),
        "python": platform.python_version(), "driver": next(iter(drivers)) if len(drivers) == 1 else None,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if any(value != expected[key] for key, value in actual.items()) or torch.get_default_dtype() != torch.float32:
        raise RuntimeError(f"frozen CUDA backend or dtype changed: {actual}")
    torch.use_deterministic_algorithms(expected["deterministic_algorithms"])
    torch.backends.cudnn.deterministic = expected["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = expected["cudnn_benchmark"]
    torch.backends.cuda.matmul.allow_tf32 = expected["tf32"]
    torch.backends.cudnn.allow_tf32 = expected["tf32"]
    return {**actual, **{key: expected[key] for key in
                         ("deterministic_algorithms", "cudnn_deterministic", "cudnn_benchmark", "tf32", "amp")}}


def preflight():
    """Read live host telemetry without resolving the data path or writing evidence."""
    backend = configure_cuda(_read(SCIENCE)["backend"])
    from .research_t01_refit_runner import resource_snapshot

    snapshot = resource_snapshot()
    if snapshot["gpu"] is None:
        raise RuntimeError("CUDA resource telemetry unavailable")
    return {"backend": backend, "resources": snapshot}


class FitBatches:
    """Load one frozen, aligned batch of whole sequences without an unpacked cache."""

    def __init__(self, read, ids, batch_sequences):
        self.read = read
        self.ids = tuple(ids)
        self.width = batch_sequences
        if (self.width <= 0 or not self.ids or len(self.ids) % self.width
                or len(self.ids) != len(set(self.ids))):
            raise ValueError("expected complete batches of distinct Fit sequences")

    def batch(self, offset):
        if type(offset) is not int or offset < 0 or offset % self.width or offset >= len(self.ids):
            raise ValueError("offset is not a frozen batch start")
        x = np.empty((self.width, SEQUENCE_LENGTH, len(FEATURE_NAMES)), dtype=np.float32)
        y = np.empty((self.width, SEQUENCE_LENGTH, len(TARGET_NAMES)), dtype=np.float32)
        for i, seq in enumerate(self.ids[offset:offset + self.width]):
            raw, target, _ = self.read(seq)
            x[i], y[i] = raw, target
        return x, y


def normalize_inputs(raw, mean, scale):
    """Same float64 operations and final float32 cast as the legacy trainer."""
    work = raw.astype(np.float64)
    work -= mean
    work /= scale
    np.clip(work, -10, 10, out=work)
    return work.astype(np.float32)


def recurrent_chunks(model, xb, chunk_rows):
    """Reset at a batch boundary; carry detached state across every row window."""
    state = None
    for begin in range(0, xb.shape[1], chunk_rows):
        end = min(begin + chunk_rows, xb.shape[1])
        prediction, state = model.forward_chunk(xb[:, begin:end], state)
        yield begin, end, prediction
        state = model.detach_state(state)


def _authorize_fit(authorization):
    if authorization is None:
        raise PermissionError("a separate E10_s17 Fit authorization is required")
    record = _read(_local(authorization))
    if (record.get("schema") != "research_v2_e10_s17_base6144_fit_authorization_v1"
            or record.get("execution_freeze_sha256") != file_hash(EXECUTION)
            or record.get("permissions") != FIT_PERMISSIONS
            or any(type(value) is not bool for value in record["permissions"].values())
            or not isinstance(record.get("user_command"), str) or not record["user_command"].strip()):
        raise PermissionError("authorization must bind the exact execution freeze and Fit only")
    return record


def _train(reader, ids, orders, recipe, device, output, ledger):
    import torch

    from .research_t01_legacy import LegacyGRU, weighted_mse
    from .research_t01_refit_runner import fit_scaler

    if torch.device(device).type != "cuda":
        raise RuntimeError("training requires the frozen CUDA device")
    batches = FitBatches(reader, ids, recipe["batch_sequences"])
    mean, scale, weight_mean = fit_scaler(batches, ids)
    if not (np.isfinite(mean).all() and np.isfinite(scale).all()
            and np.isfinite(weight_mean).all() and np.all(weight_mean > 0)):
        raise ValueError("invalid Fit-only scaler or target weights")
    scaler_path = output / "scaler.npz"
    np.savez(scaler_path, mean=mean, scale=scale, weight_mean=weight_mean)
    scaler_sha = file_hash(scaler_path)
    ledger.append("fit_scaler_complete", scaler_sha256=scaler_sha)

    model = LegacyGRU(recipe["seed"]).to(device).train()
    options = recipe["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"],
        betas=tuple(options["betas"]), eps=options["eps"], amsgrad=options["amsgrad"],
        foreach=options["foreach"], fused=options["fused"],
    )
    total_steps = 0
    for epoch, starts in enumerate(orders, start=1):
        loss_sum, steps = 0.0, 0
        for offset in starts:
            raw, target = batches.batch(offset)
            xb = torch.from_numpy(normalize_inputs(raw, mean, scale)).to(device)
            yb = torch.from_numpy(np.clip(target, -2, 2)).to(device)
            del raw, target
            optimizer.zero_grad(set_to_none=True)
            for begin, end, prediction in recurrent_chunks(model, xb, recipe["tbptt_rows"]):
                loss = weighted_mse(prediction, yb[:, begin:end], weight_mean, first_step=begin)
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite neural loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                loss_sum += float(loss.detach())
                steps += 1
                optimizer.zero_grad(set_to_none=True)
            del xb, yb, prediction, loss
        total_steps += steps
        torch.cuda.synchronize(device)
        checkpoint = output / f"epoch-{epoch:03d}.pt"
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({
            "family": "gru", "seed": recipe["seed"], "epoch": epoch,
            "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        }, temporary)
        temporary.replace(checkpoint)
        checkpoint_sha = file_hash(checkpoint)
        ledger.append("epoch_complete", epoch=epoch, steps=steps, mean_loss=loss_sum / steps,
                      checkpoint=checkpoint.name, checkpoint_sha256=checkpoint_sha)
    if total_steps != recipe["optimizer_steps"]:
        raise RuntimeError("incomplete frozen optimizer schedule")
    return {"epoch": len(orders), "optimizer_steps": total_steps, "scaler_sha256": scaler_sha,
            "checkpoint": checkpoint.name, "checkpoint_sha256": checkpoint_sha}


def run_fit(authorization=None):
    """No data resolution, fit, or output creation before the separate Fit gate."""
    authorized = _authorize_fit(authorization)
    execution = _verify_execution()
    science, ids, groups, orders, binding = verify_science()
    if EVIDENCE.exists():
        raise FileExistsError("prior attempt exists; automatic restart/resume is disabled")

    from .paths import DEFAULT_CONFIG, load_data_paths
    from .research_scale_compare import ExactReader
    from .research_scale_io import Ledger

    admission = preflight()
    sealed = _read(CALIBRATION)["data"]
    if (file_hash(DEFAULT_CONFIG) != sealed["path_config_sha256"]
            or sealed["train_bytes"] != binding["bytes"]
            or sealed["train_footer_sha256"] != binding["footer_sha256"]
            or str(load_data_paths().train.resolve()) != sealed["train_path"]):
        raise ValueError("resolved train source differs from the frozen calibration source")
    protocol = {"source_binding": binding, "evaluation": {"seq_ix": []}}
    with closing(ExactReader(protocol, ids)) as reader:
        if [reader.index[seq] for seq in ids] != groups:
            raise ValueError("Fit reader changed the frozen row-group order")
        EVIDENCE.mkdir(parents=True, exist_ok=False)
        (EVIDENCE / "scientific.freeze.snapshot.json").write_bytes(SCIENCE.read_bytes())
        (EVIDENCE / "execution.freeze.snapshot.json").write_bytes(EXECUTION.read_bytes())
        write_json(EVIDENCE / "fit.authorization.snapshot.json", authorized, exclusive=True)
        write_json(EVIDENCE / "fit.membership.json", {"seq_ix": ids, "row_groups": groups}, exclusive=True)
        write_json(EVIDENCE / "preflight.json", admission, exclusive=True)
        with closing(Ledger(EVIDENCE)) as ledger:
            ledger.append("fit_started", execution_freeze_sha256=authorized["execution_freeze_sha256"],
                          scientific_freeze_sha256=execution["scientific_freeze_sha256"])
            try:
                result = _train(reader, ids, orders, science["fit_recipe"], science["backend"]["device"],
                                EVIDENCE, ledger)
            except BaseException as error:
                ledger.append("fit_stopped", error_type=type(error).__name__, error=str(error))
                raise
            last = ledger.append("fit_completed", **result)
            result = {**result, "status": "fit_complete", "ledger_last_event_sha256": last["sha256"],
                      "execution_freeze_sha256": authorized["execution_freeze_sha256"],
                      "evaluation146_scored": False, "u512_scored": False}
            write_json(EVIDENCE / "fit.complete.json", result, exclusive=True)
            return result

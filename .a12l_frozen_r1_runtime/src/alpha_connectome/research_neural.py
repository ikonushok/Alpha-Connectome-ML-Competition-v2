"""Shared float32 neural training; never opens Compare.

``train_neural(store, recipe_id, model, output_dir, predict_sequence_factory)``
uses the shared ``research.evaluate`` on Tune at epochs 1 and 3. The factory is
called with a fixed checkpoint model; GRU can therefore use its native C++
predictor. Optional ``evaluate_callback`` has the same four positional arguments
as ``evaluate(store, role, predictor, output_dir)`` and must return its metrics.

The coordinator freezes data/scaler/protocol provenance and admits the CUDA fit
before calling this function. ``provenance`` optionally embeds that binding in
prefit.json; store.provenance is used when available. This module additionally
records memberships, local source/config/version SHA, initial weights, optimizer
state, epoch orders, Tune selections, failure history and measured resources.
Real training requires CUDA. ``train_epoch`` is also usable on synthetic CPU
fixtures, without creating experiment evidence or reading external data.

``protocol_path=None`` retains the original W1 TOML and validation. An explicit
absolute JSON/TOML path must resolve below EVIDENCE_ROOT. Its complete sections
``scope/data/features.X0/scaler/loss/evaluation/neural_common`` retain the W1
scientific and optimizer contracts (no defaults are merged). The only loss
extension is ``loss.neural_kind="mse"`` with the exact MSE_NEURAL_DESCRIPTION
in ``loss.neural``. Missing neural_kind retains the complete legacy weighted
contract; explicit "weighted_mse" is equivalent. Both objectives clip targets
but leave outputs raw, average over both targets and scored rows, and skip empty
optimizer steps. Target-derived weight metadata remains bound for provenance;
MSE does not use those weights in its arithmetic. Only scaler.fit_part
is a stage-specific nonempty description; seed-dependent order/RNG descriptions
must name the chosen seed. protocol requires id, status="frozen",
run_permission=true, seed (17 or 19), and split_manifest (repository-relative or
absolute existing JSON/TOML). neural_common explicitly supplies epochs (3 or 10)
and ascending unique checkpoint_epochs within 1..epochs.

Each explicit recipes[recipe_id] requires:
    model_module: exact type(model).__module__
    model_class: exact type(model).__qualname__
    representation: "X0" (legacy default), or explicit "X1"
    input_size: 448 for X1, matching model.input_size and model.representation
    context_steps: exact nonnegative integer model.context_steps
    model_source_sha256: SHA256 of inspect.getfile(type(model))
    initial_state_sha256: state_sha256(model), initialized on CPU with this seed
Other recipe fields are retained as descriptive metadata, not trainer options.
The split uses active_seq_ix or memberships with disjoint integer lists, including
fit/tune. The extension store's own protocol.json must bind source_recipe_sha256
to the explicit file and source_manifest_sha256 to the split; ready/scaler/weight
and Compare checks remain those of _store_binding. Outputs stay in that store.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import tomllib
from typing import Any

import numpy as np
import torch
from torch import nn

from .features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "configs" / "pilot_wave1.toml"
EVIDENCE_ROOT = ROOT / "artifacts" / "runs" / "research_20261101"
MSE_NEURAL_DESCRIPTION = (
    "sum_k sum_valid_rows((raw_output_k - clipped_target_k)^2) / "
    "(2 * valid_rows_in_batch)"
)
BACKWARD_RETRY_SCALES = tuple(
    2.0 ** -exponent for exponent in (0, 16, 32, 48, 64, 80, 96)
)


def _read_document(path: Path) -> tuple[dict, str]:
    payload = path.read_bytes()
    if path.suffix.lower() == ".json":
        document = json.loads(payload.decode("utf-8-sig"))
    elif path.suffix.lower() == ".toml":
        document = tomllib.loads(payload.decode("utf-8-sig"))
    else:
        raise ValueError("protocol/split must be a JSON or TOML file")
    if not isinstance(document, dict):
        raise ValueError("protocol/split must be an object")
    return document, hashlib.sha256(payload).hexdigest()


def _read_protocol(protocol_path: Path | str | None = None) -> tuple[dict, Path, str]:
    path = PROTOCOL_PATH if protocol_path is None else Path(protocol_path)
    if protocol_path is not None:
        if not path.is_absolute():
            raise ValueError("explicit protocol_path must be absolute")
        path = path.resolve()
        if not path.is_relative_to(EVIDENCE_ROOT.resolve()):
            raise ValueError("explicit protocol_path must resolve inside research evidence")
    document, digest = _read_document(path)
    return document, path.resolve(), digest


def load_protocol(protocol_path: Path | str | None = None) -> dict:
    """Read exactly one document; never merge missing fields from the W1 default."""
    return _read_protocol(protocol_path)[0]


def epoch_order(ids: Sequence[int], epoch: int, seed: int = 17) -> list[int]:
    """Use literal newline bytes, epoch numbered from one, numeric tie-break."""
    if epoch < 1 or len(set(ids)) != len(ids):
        raise ValueError("epoch must be positive and sequence IDs must be unique")
    return sorted(
        (int(seq_ix) for seq_ix in ids),
        key=lambda seq_ix: (
            hashlib.sha256(
                f"pilot_wave1_v1/epoch\n{seed}\n{epoch}\n{seq_ix}\n".encode("ascii")
            ).digest(), seq_ix,
        ),
    )


def weighted_mse(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
    fit_weight_mean: torch.Tensor,
) -> torch.Tensor | None:
    """Raw-output MSE, clipped targets, Fit-global per-target normalization.

    Select rows before arithmetic: NaN in an unscored target is allowed and must
    not enter either the loss or its gradients. Empty masks return None so even
    AdamW's decoupled decay is skipped while the caller still advances state.
    """
    if prediction.ndim != 3 or prediction.shape[-1] != 2:
        raise ValueError("prediction must have shape [batch, time, 2]")
    if target.shape != prediction.shape or mask.shape != prediction.shape[:2]:
        raise ValueError("target/mask shapes do not match prediction")
    if prediction.dtype != torch.float32 or mask.dtype != torch.bool:
        raise ValueError("prediction must be float32 and mask must be bool")
    mean = torch.as_tensor(fit_weight_mean, dtype=torch.float32, device=prediction.device)
    if mean.shape != (2,) or not torch.isfinite(mean).all() or not (mean > 0).all():
        raise ValueError("Fit weight means must be two finite positive values")
    rows = int(mask.sum().item())
    if not rows:
        return None
    selected_target = target[mask].to(dtype=torch.float32)
    selected_prediction = prediction[mask]
    if not torch.isfinite(selected_target).all() or not torch.isfinite(selected_prediction).all():
        raise FloatingPointError("scored target/prediction contains NaN or Inf")
    clipped = selected_target.clamp(-2.0, 2.0)
    loss = ((clipped.abs() / mean) * (selected_prediction - clipped).square()).sum()
    loss = loss / (2 * rows)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite weighted MSE")
    return loss


def mse(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
) -> torch.Tensor | None:
    """Unit-weight MSE on masked rows, with clipped targets and raw outputs.

    Mask before arithmetic so unscored NaN/Inf cannot affect loss or gradients.
    An empty mask still lets the trainer advance state without an AdamW step.
    """
    if prediction.ndim != 3 or prediction.shape[-1] != 2:
        raise ValueError("prediction must have shape [batch, time, 2]")
    if target.shape != prediction.shape or mask.shape != prediction.shape[:2]:
        raise ValueError("target/mask shapes do not match prediction")
    if prediction.dtype != torch.float32 or mask.dtype != torch.bool:
        raise ValueError("prediction must be float32 and mask must be bool")
    rows = int(mask.sum().item())
    if not rows:
        return None
    selected_target = target[mask].to(dtype=torch.float32)
    selected_prediction = prediction[mask]
    if not torch.isfinite(selected_target).all() or not torch.isfinite(selected_prediction).all():
        raise FloatingPointError("scored target/prediction contains NaN or Inf")
    clipped = selected_target.clamp(-2.0, 2.0)
    loss = (selected_prediction - clipped).square().sum() / (2 * rows)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite MSE")
    return loss


def detach_state(state):
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.detach()
    if isinstance(state, tuple):
        return tuple(detach_state(item) for item in state)
    if isinstance(state, list):
        return [detach_state(item) for item in state]
    if isinstance(state, dict):
        return {key: detach_state(item) for key, item in state.items()}
    raise TypeError(f"unsupported recurrent state type: {type(state).__name__}")


def make_optimizer(model: nn.Module, config: Mapping | None = None) -> torch.optim.AdamW:
    cfg = load_protocol()["neural_common"] if config is None else config
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg["learning_rate"], betas=tuple(cfg["betas"]), eps=cfg["epsilon"],
        amsgrad=cfg["amsgrad"], foreach=cfg["foreach"], fused=cfg["fused"],
    )


def _input_representation(model, representation):
    if representation not in ("X0", "X1"):
        raise ValueError("representation must be X0 or X1")
    if getattr(model, "representation", "X0") != representation:
        raise ValueError("model representation differs from the explicit input contract")
    if representation == "X1" and (type(getattr(model, "input_size", None)) is not int or model.input_size != 448):
        raise ValueError("X1 model must explicitly declare input_size=448")
    return 112 if representation == "X0" else 448


def _read_batch(store, ids, representation, expected_steps, warmup_steps):
    if representation not in ("X0", "X1"):
        raise ValueError("unknown input representation")
    width = len(FEATURE_NAMES) * (4 if representation == "X1" else 1)
    values = []
    for seq_ix in ids:
        x, y, mask = (np.asarray(item) for item in store.get(seq_ix, representation))
        if x.ndim != 2 or x.shape[1] != width or x.dtype != np.float32:
            raise ValueError(f"store {representation} inputs must be scaled float32 [time,{width}]")
        if y.shape != (len(x), 2) or y.dtype != np.float32:
            raise ValueError("store targets must be float32 [time,2]")
        if mask.shape != (len(x),) or mask.dtype != np.bool_:
            raise ValueError("store mask must be bool [time]")
        if expected_steps is not None and len(x) != expected_steps:
            raise ValueError("a sequence must contain every expected row")
        if not len(x) or mask[:warmup_steps].any():
            raise ValueError("empty sequence or scored warmup rows")
        if not np.isfinite(x).all() or not np.isfinite(y[mask]).all():
            raise FloatingPointError("nonfinite inputs or scored targets")
        values.append((x, y, mask))
    if len({len(item[0]) for item in values}) != 1:
        raise ValueError("sequences in a batch must have equal lengths; no padding")
    return tuple(np.stack([value[i] for value in values]) for i in range(3))


def train_epoch(
    store, model: nn.Module, optimizer: torch.optim.Optimizer,
    ordered_ids: Sequence[int], *, device: torch.device | str,
    batch_sequences: int = 8, chunk_steps: int = 256,
    expected_steps: int | None = 20_000, warmup_steps: int = 99,
    gradient_norm_clip: float = 1.0, gradient_norm_type: float = 2.0,
    loss_kind: str = "weighted_mse", representation: str = "X0",
) -> dict:
    """One ordered epoch; batch slots always contain entire separate sequences.

    Real fits get loss_kind from the validated frozen protocol in train_neural.
    The keyword is also available for synthetic CPU tests; no callable dispatch.
    """
    if not isinstance(loss_kind, str) or loss_kind not in ("weighted_mse", "mse"):
        raise ValueError("loss_kind must be weighted_mse or mse")
    _input_representation(model, representation)
    if not ordered_ids or len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("epoch membership must be nonempty and unique")
    if batch_sequences <= 0 or chunk_steps <= 0:
        raise ValueError("batch_sequences/chunk_steps must be positive")
    device = torch.device(device)
    weight_mean = torch.as_tensor(np.array(store.weight_mean, copy=True), device=device)
    if weight_mean.dtype != torch.float32:
        raise ValueError("store Fit weight means must be float32")
    context_steps = model.context_steps
    if not isinstance(context_steps, int) or context_steps < 0:
        raise ValueError("model.context_steps must be a nonnegative integer")
    model.train()
    rows = scored_rows = updates = empty_chunks = 0
    backward_nonfinite_attempts = backward_recovered_steps = 0
    minimum_backward_scale = 1.0
    backward_scale_counts = {str(scale): 0 for scale in BACKWARD_RETRY_SCALES}
    loss_sum = max_gradient_norm = 0.0
    started = time.perf_counter()
    for offset in range(0, len(ordered_ids), batch_sequences):
        batch_ids = ordered_ids[offset:offset + batch_sequences]
        inputs, targets, masks = _read_batch(store, batch_ids, representation, expected_steps, warmup_steps)
        state = None if context_steps else model.initial_state(len(batch_ids), device)
        for start in range(0, inputs.shape[1], chunk_steps):
            stop = min(start + chunk_steps, inputs.shape[1])
            left = max(0, start - context_steps) if context_steps else start
            x = torch.tensor(inputs[:, left:stop], device=device)
            y = torch.tensor(targets[:, start:stop], device=device)
            mask = torch.tensor(masks[:, start:stop], device=device)
            optimizer.zero_grad(set_to_none=True)
            # TCN recomputes all context using the *current* weights. Its previous
            # activations/state must not cross optimizer steps.
            if context_steps:
                state = None
            nonempty = bool(mask.any().item())
            with torch.set_grad_enabled(nonempty):
                prediction, next_state = model.forward_chunk(x, state)
                if prediction.shape != (len(batch_ids), stop - left, 2):
                    raise ValueError("model.forward_chunk returned an incorrect shape")
                if prediction.dtype != torch.float32:
                    raise ValueError("model predictions must be float32")
                prediction = prediction[:, start - left:]
                loss = (weighted_mse(prediction, y, mask, weight_mean)
                        if loss_kind == "weighted_mse" else mse(prediction, y, mask))
            state = None if context_steps else detach_state(next_state)
            rows += len(batch_ids) * (stop - start)
            count = int(mask.sum().item())
            scored_rows += count
            if loss is None:
                empty_chunks += 1
                continue
            loss_value = float(loss.detach().item())
            norm = None
            selected_scale = None
            for attempt, backward_scale in enumerate(BACKWARD_RETRY_SCALES):
                optimizer.zero_grad(set_to_none=True)
                scaled_loss = loss if backward_scale == 1.0 else loss * backward_scale
                scaled_loss.backward(retain_graph=attempt < len(BACKWARD_RETRY_SCALES) - 1)
                try:
                    norm = clip_grad_norm_stable_(
                        model.parameters(), gradient_norm_clip,
                        norm_type=gradient_norm_type, gradient_scale=backward_scale,
                    )
                except RuntimeError as error:
                    if str(error) != "L2 gradient norm is non-finite":
                        raise
                    backward_nonfinite_attempts += 1
                    continue
                selected_scale = backward_scale
                break
            if selected_scale is None or norm is None:
                raise RuntimeError("L2 gradient norm remains non-finite after backward retries")
            backward_scale_counts[str(selected_scale)] += 1
            minimum_backward_scale = min(minimum_backward_scale, selected_scale)
            if selected_scale < 1.0:
                backward_recovered_steps += 1
            max_gradient_norm = max(max_gradient_norm, norm)
            optimizer.step()
            updates += 1
            loss_sum += loss_value * count
            del loss, scaled_loss, prediction, next_state
    return {
        "sequences": len(ordered_ids), "rows": rows, "scored_rows": scored_rows,
        "optimizer_steps": updates, "empty_chunks": empty_chunks,
        "loss_kind": loss_kind,
        loss_kind: loss_sum / scored_rows if scored_rows else None,
        "maximum_preclip_gradient_norm": max_gradient_norm,
        "backward_nonfinite_attempts": backward_nonfinite_attempts,
        "backward_recovered_steps": backward_recovered_steps,
        "minimum_backward_scale": minimum_backward_scale,
        "backward_scale_counts": backward_scale_counts,
        "wall_seconds": time.perf_counter() - started,
    }


@torch.no_grad()
def clip_grad_norm_stable_(
    parameters, max_norm: float, *, norm_type: float = 2.0,
    gradient_scale: float = 1.0,
) -> float:
    """Clip finite gradients using a float64 L2 reduction.

    The frozen neural recipes use an L2 norm. Reducing squared float32
    gradients in float32 can overflow even when every gradient is finite, so
    the norm alone is promoted; gradients and the optimizer remain float32.
    """
    maximum = float(max_norm)
    order = float(norm_type)
    applied_scale = float(gradient_scale)
    if not math.isfinite(maximum) or maximum < 0:
        raise ValueError("max_norm must be finite and nonnegative")
    if order != 2.0:
        raise ValueError("stable gradient clipping supports only the frozen L2 norm")
    if not math.isfinite(applied_scale) or not 0.0 < applied_scale <= 1.0:
        raise ValueError("gradient_scale must be finite and in (0, 1]")
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    component_norms = []
    for gradient in gradients:
        values = gradient.coalesce().values() if gradient.is_sparse else gradient
        component_norms.append(float(torch.linalg.vector_norm(
            values.detach(), ord=2, dtype=torch.float64,
        ).item()))
    scaled_norm = math.hypot(*component_norms)
    if not math.isfinite(scaled_norm):
        raise RuntimeError("L2 gradient norm is non-finite")
    if scaled_norm == 0.0 and any(torch.count_nonzero(
            gradient.coalesce().values() if gradient.is_sparse else gradient
    ).item() for gradient in gradients):
        raise RuntimeError("L2 gradient norm underflowed after backward scaling")
    total_norm = scaled_norm / applied_scale
    if not math.isfinite(total_norm):
        raise RuntimeError("L2 gradient norm is non-finite")
    scale = min(maximum / (total_norm + 1e-6), 1.0) / applied_scale
    for gradient in gradients:
        gradient.mul_(scale)
    return total_norm


def _host_memory() -> dict:
    """Read physical RAM availability without adding a system-monitor dependency."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong) for name in (
                    "total_physical", "available_physical", "total_pagefile",
                    "available_pagefile", "total_virtual", "available_virtual", "available_extended",
                )
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed during RAM preflight")
        return {"total_bytes": status.total_physical, "available_bytes": status.available_physical}
    return {
        "total_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "available_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES"),
    }


def configure_runtime(device: str = "cuda") -> dict:
    """Fail on unavailable CUDA or determinism, without a CPU/precision fallback."""
    selected = torch.device(device)
    if selected.type != "cuda":
        raise ValueError("real neural fits require an explicit CUDA device")
    if selected.index is None:
        selected = torch.device("cuda:0")
    workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if workspace not in (":4096:8", ":16:8"):
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG is incompatible with determinism")
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() > 4:
        torch.set_num_interop_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no silent device fallback")
    torch.cuda.set_device(selected)
    free, total = torch.cuda.mem_get_info(selected)
    if free <= 0:
        raise RuntimeError("CUDA preflight reports no free memory")
    torch.cuda.reset_peak_memory_stats(selected)
    try:
        processes = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        processes_info = {"returncode": processes.returncode, "stdout": processes.stdout, "stderr": processes.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        processes_info = {"unavailable": str(exc)}
    return {
        "python": platform.python_version(), "numpy": np.__version__,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "platform": platform.platform(),
        "device": str(selected), "gpu": torch.cuda.get_device_name(selected),
        "free_gpu_bytes": free, "total_gpu_bytes": total,
        "cpu_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32": False, "dtype": "float32", "cublas_workspace_config": workspace,
        "gpu_processes": processes_info,
        "host_ram": _host_memory(),
    }


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def state_sha256(model: nn.Module) -> str:
    """Canonical tensor payload hash, independent of torch.save ZIP timestamps."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(_json_bytes([name, str(value.dtype), list(value.shape)]))
        digest.update(b"\n")
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _write_json(path: Path, value) -> None:
    # Exclusive files make a repeated fit a separate recorded attempt, never an overwrite.
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _log(path: Path, event: str, **details) -> None:
    row = {"utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(_json_bytes(row).decode("utf-8") + "\n")


def _snapshot(model: nn.Module) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _store_binding(store, representation="X0") -> dict:
    """Link the coordinator's pre-fit data/scaler hashes without rereading data."""
    if not hasattr(store, "root"):
        return dict(getattr(store, "provenance", {}))
    root = Path(store.root).resolve()
    if not root.is_relative_to(ROOT):
        raise ValueError("store evidence must be inside this repository")
    if (root / "compare_open.json").exists():
        raise PermissionError("neural Fit/Tune selection is closed after Compare opens")
    if representation not in ("X0", "X1"):
        raise ValueError("unknown scaler representation")
    scaler_name = f"scaler_{representation}.npz"
    paths = {name: root / name for name in (
        "protocol.json", "ready.json", scaler_name, "weight_mean.npy",
    )}
    hashes = {name: _sha_file(path) for name, path in paths.items()}
    frozen = json.loads(paths["protocol.json"].read_text(encoding="utf-8"))
    ready = json.loads(paths["ready.json"].read_text(encoding="utf-8"))
    if frozen.get("status") != "frozen" or frozen.get("run_permission") is not True:
        raise ValueError("coordinator has not frozen/authorized this stage")
    if ready["protocol_sha256"] != hashes["protocol.json"]:
        raise ValueError("prepared data do not match frozen protocol")
    if ready["scaler_sha256"][representation] != hashes[scaler_name]:
        raise ValueError(f"{representation} scaler changed after preparation")
    if representation == "X1":
        if len(store.scalers[representation]) != 2:
            raise ValueError("X1 scaler must contain mean and scale")
        with np.load(paths[scaler_name], allow_pickle=False) as saved:
            for name, actual in zip(("mean", "scale"), store.scalers[representation]):
                expected, actual = saved[name], np.asarray(actual)
                if (expected.dtype != np.float32 or expected.shape != (448,)
                        or actual.dtype != np.float32 or not np.array_equal(actual, expected)
                        or not np.isfinite(expected).all() or (name == "scale" and np.any(expected <= 0))):
                    raise ValueError("X1 in-memory scaler differs from frozen float32 values")
    for role in ("fit", "tune"):
        if list(store.ids(role)) != frozen["memberships"][role]:
            raise ValueError("store membership differs from frozen protocol")
    if not np.array_equal(np.load(paths["weight_mean.npy"]), store.weight_mean):
        raise ValueError("store Fit weight mean differs from serialized values")
    return {"root": str(root.relative_to(ROOT)), "file_sha256": hashes}


def _require_contract(actual, expected, location: str) -> None:
    """Require every declared scientific field, with strict booleans/integers."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError(f"missing/incomplete protocol section: {location}")
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f"missing protocol field: {location}.{key}")
            _require_contract(actual[key], value, f"{location}.{key}")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"scientific contract mismatch: {location}")
        for index, value in enumerate(expected):
            _require_contract(actual[index], value, f"{location}[{index}]")
        return
    if isinstance(expected, (bool, int)) and type(actual) is not type(expected):
        raise ValueError(f"scientific contract type mismatch: {location}")
    if actual != expected:
        raise ValueError(f"scientific contract mismatch: {location}")


def _split_source(protocol) -> Path:
    value = protocol.get("protocol", {}).get("split_manifest")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("protocol.split_manifest must name an existing manifest")
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError("split_manifest must exist inside this repository")
    return path


def _validate_loss_contract(protocol, reference, *, explicit: bool) -> None:
    actual = protocol.get("loss")
    if not isinstance(actual, dict):
        raise ValueError("missing/incomplete protocol section: loss")
    kind = actual.get("neural_kind", "weighted_mse")
    if not isinstance(kind, str) or kind not in ("weighted_mse", "mse"):
        raise ValueError("loss.neural_kind must be weighted_mse or mse")
    if kind == "mse" and not explicit:
        raise ValueError("MSE requires an explicit frozen protocol")
    expected = dict(reference["loss"])
    # Mode is the sole optional legacy field. No other missing field is merged.
    expected.pop("neural_kind", None)
    if kind == "mse":
        expected["neural"] = MSE_NEURAL_DESCRIPTION
    _require_contract(actual, expected, "loss")


def _validate_explicit_recipe(protocol, recipe_id, model) -> None:
    header = protocol.get("protocol")
    if not isinstance(header, dict):
        raise ValueError("missing protocol section")
    if header.get("status") != "frozen" or header.get("run_permission") is not True:
        raise ValueError("explicit protocol must be frozen with run_permission=true")
    if not isinstance(header.get("id"), str) or not header["id"].strip():
        raise ValueError("protocol.id must be a nonempty string")
    seed = header.get("seed")
    if type(seed) is not int or seed not in (17, 19):
        raise ValueError("explicit protocol.seed must be 17 or 19")
    _split_source(protocol)
    recipes = protocol.get("recipes")
    if not isinstance(recipes, dict) or not isinstance(recipes.get(recipe_id), dict):
        raise ValueError("recipe ID needs its own complete recipes entry")
    recipe = recipes[recipe_id]
    required = ("model_module", "model_class", "representation", "context_steps",
                "model_source_sha256", "initial_state_sha256")
    if any(key not in recipe for key in required):
        raise ValueError("recipe specification missing module/class/context/representation/SHA")
    if recipe["model_module"] != type(model).__module__ or recipe["model_class"] != type(model).__qualname__:
        raise ValueError("recipe model module/class does not match the supplied model")
    context = recipe["context_steps"]
    if type(context) is not int or context < 0 or type(getattr(model, "context_steps", None)) is not int or model.context_steps != context:
        raise ValueError("recipe context_steps must exactly match the nonnegative model context")
    representation = recipe["representation"]
    _input_representation(model, representation)
    if representation == "X1" and (type(recipe.get("input_size")) is not int or recipe["input_size"] != 448):
        raise ValueError("explicit X1 recipe requires input_size=448")
    if not callable(getattr(model, "initial_state", None)) or not callable(getattr(model, "forward_chunk", None)):
        raise TypeError("model must implement initial_state and forward_chunk")
    parameters = list(model.parameters())
    if not parameters or any(parameter.dtype != torch.float32 or parameter.device.type != "cpu" for parameter in parameters):
        raise ValueError("models must arrive initialized in float32 on CPU")
    if any(buffer.device.type != "cpu" or (buffer.is_floating_point() and buffer.dtype != torch.float32) for buffer in model.buffers()):
        raise ValueError("model buffers must arrive on CPU with float32 floating buffers")
    if hasattr(model, "initialization_seed") and model.initialization_seed != seed:
        raise ValueError("model initialization_seed differs from protocol.seed")
    for key in ("model_source_sha256", "initial_state_sha256"):
        digest = recipe[key]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"recipes entry needs a lowercase SHA256: {key}")
    source = Path(inspect.getfile(type(model))).resolve()
    if not source.is_relative_to(ROOT) or _sha_file(source) != recipe["model_source_sha256"]:
        raise ValueError("model source differs from frozen recipe")
    if state_sha256(model) != recipe["initial_state_sha256"]:
        raise ValueError("initial model state differs from frozen recipe")

    # The complete W1 scientific contract is canonical. These are validation
    # comparisons only: no missing execution option is filled from that document.
    reference = load_protocol()
    for section in ("scope", "evaluation"):
        _require_contract(protocol.get(section), reference[section], section)
    _validate_loss_contract(protocol, reference, explicit=True)
    _require_contract(protocol.get("features", {}).get("X0"), reference["features"]["X0"], "features.X0")
    if representation == "X1":
        _require_contract(protocol.get("features", {}).get("X1"), reference["features"]["X1"], "features.X1")
    data_contract = dict(reference["data"])
    data_contract["neural_epoch_order"] = data_contract["neural_epoch_order"].replace("\\n17\\n", f"\\n{seed}\\n")
    _require_contract(protocol.get("data"), data_contract, "data")
    scaler_contract = {key: value for key, value in reference["scaler"].items() if key != "fit_part"}
    _require_contract(protocol.get("scaler"), scaler_contract, "scaler")
    fit_part = protocol["scaler"].get("fit_part")
    if not isinstance(fit_part, str) or not fit_part.strip():
        raise ValueError("scaler.fit_part must explicitly describe the stage Fit part")
    common_contract = {key: value for key, value in reference["neural_common"].items()
                       if key not in ("epochs", "checkpoint_epochs", "initialization_rng")}
    common_contract["initialization_rng"] = reference["neural_common"]["initialization_rng"].replace("manual_seed(17)", f"manual_seed({seed})")
    _require_contract(protocol.get("neural_common"), common_contract, "neural_common")
    common = protocol["neural_common"]
    epochs = common.get("epochs")
    if type(epochs) is not int or epochs not in (3, 10):
        raise ValueError("neural_common.epochs must explicitly be 3 or 10")
    checkpoints = common.get("checkpoint_epochs")
    if (not isinstance(checkpoints, list) or not checkpoints
            or any(type(epoch) is not int or epoch < 1 or epoch > epochs for epoch in checkpoints)
            or checkpoints != sorted(set(checkpoints))):
        raise ValueError("checkpoint_epochs must be explicit, nonempty, ascending unique epochs in range")


def _validate_explicit_store(store, protocol, protocol_sha: str, split_path: Path, split_sha: str,
                             representation="X0") -> dict:
    if not hasattr(store, "root"):
        raise ValueError("explicit protocols require their own bound store root")
    root = Path(store.root).resolve()
    if not root.is_relative_to(EVIDENCE_ROOT.resolve()):
        raise ValueError("extension store root must be inside research evidence")
    binding = _store_binding(store, representation)
    frozen = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if frozen.get("source_recipe_sha256") != protocol_sha:
        raise ValueError("store is not bound to the explicit protocol SHA")
    if frozen.get("source_manifest_sha256") != split_sha:
        raise ValueError("store is not bound to the explicit split SHA")
    manifest, actual_sha = _read_document(split_path)
    if actual_sha != split_sha:
        raise ValueError("split_manifest changed while being read")
    memberships = manifest.get("active_seq_ix", manifest.get("memberships"))
    if not isinstance(memberships, dict) or not all(role in memberships for role in ("fit", "tune")):
        raise ValueError("split_manifest needs active_seq_ix or memberships with fit/tune")
    if "active_seq_ix" in manifest and "memberships" in manifest and manifest["active_seq_ix"] != manifest["memberships"]:
        raise ValueError("split manifest contains conflicting memberships")
    seen = set()
    for role, ids in memberships.items():
        if not isinstance(ids, list) or any(type(seq_ix) is not int for seq_ix in ids):
            raise ValueError("split memberships must be lists of integer sequence IDs")
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError("split memberships must contain disjoint whole sequences")
        seen.update(ids)
        if role in ("fit", "tune") and (not ids or ids != list(store.ids(role))):
            raise ValueError("explicit split Fit/Tune differs from the store")
    return binding


def _validate_recipe(protocol, recipe_id, model) -> None:
    if recipe_id not in ("W1-MLP", "W1-GRU", "W1-TCN"):
        raise ValueError("unsupported P1 neural recipe")
    _validate_loss_contract(protocol, load_protocol(), explicit=False)
    common = protocol["neural_common"]
    expected = {
        "dtype": "float32", "mixed_precision": False, "tf32": False,
        "epochs": 3, "checkpoint_epochs": [1, 3], "batch_sequences": 8,
        "chunk_steps": 256, "optimizer": "AdamW", "scheduler": "none; constant learning rate",
        "gradient_accumulation": 1, "dropout": 0.0, "batch_normalization": False,
        "deterministic_algorithms": True, "cudnn_benchmark": False,
    }
    if any(common[key] != value for key, value in expected.items()):
        raise ValueError("the neural protocol changed; review trainer binding before running")
    if protocol["data"]["sequence_length"] != 20_000 or protocol["data"]["warmup_steps"] != 99:
        raise ValueError("unexpected sequence/warmup contract")
    if protocol["protocol"]["seed"] != 17:
        raise ValueError("unexpected wave seed")
    expected_context = 252 if recipe_id == "W1-TCN" else 0
    if model.context_steps != expected_context:
        raise ValueError("model context does not match recipe")
    if any(parameter.dtype != torch.float32 or parameter.device.type != "cpu" for parameter in model.parameters()):
        raise ValueError("models must arrive initialized in float32 on CPU")
    if not callable(getattr(model, "initial_state", None)) or not callable(getattr(model, "forward_chunk", None)):
        raise TypeError("model must implement initial_state and forward_chunk")


def train_neural(
    store, recipe_id: str, model: nn.Module, output_dir: Path | str,
    predict_sequence_factory: Callable[[nn.Module], Callable], *,
    evaluate_callback: Callable | None = None, device: str = "cuda",
    provenance: Mapping[str, Any] | None = None,
    protocol_path: Path | str | None = None,
) -> dict:
    """Train the explicit duration, select on Tune, reload winner, return selected.json.

    With protocol_path=None the original W1 3-epoch/1-and-3 policy is unchanged.
    Explicit protocols require the complete frozen schema in this module's docstring.

    Does not read Compare, Meta, Confirm, official valid or any raw data path.
    The output directory must be inside this checkout. The coordinator's
    binding.json may be in that directory or its parent (the common runner uses
    attempt_XX/fit). Synthetic stubs may use an unbound empty directory.
    Failures are logged and re-raised; no retry/resume/extra epoch is initiated.
    """
    protocol, protocol_source, protocol_sha = _read_protocol(protocol_path)
    explicit = protocol_path is not None
    if explicit:
        _validate_explicit_recipe(protocol, recipe_id, model)
    else:
        _validate_recipe(protocol, recipe_id, model)
    loss_kind = protocol["loss"].get("neural_kind", "weighted_mse")
    representation = protocol["recipes"][recipe_id]["representation"] if explicit else "X0"
    split_source = _split_source(protocol)
    split_sha = _sha_file(split_source)
    if explicit:
        _validate_explicit_store(store, protocol, protocol_sha, split_source, split_sha, representation)
    if evaluate_callback is None:
        from .research import evaluate
        if representation == "X0":
            evaluate_callback = evaluate
        else:
            evaluate_callback = lambda store, role, predictor, output: evaluate(
                store, role, predictor, output, representation=representation)
    fit_ids, tune_ids = list(store.ids("fit")), list(store.ids("tune"))
    if not fit_ids or not tune_ids or set(fit_ids) & set(tune_ids):
        raise ValueError("Fit/Tune must be nonempty and disjoint")
    if len(set(fit_ids)) != len(fit_ids) or len(set(tune_ids)) != len(tune_ids):
        raise ValueError("duplicate Fit/Tune sequence IDs")
    output_dir = Path(output_dir).resolve()
    if not output_dir.is_relative_to(ROOT):
        raise ValueError("training evidence must remain inside this repository")
    if explicit and not output_dir.is_relative_to(Path(store.root).resolve()):
        raise ValueError("explicit protocol output must remain inside its own store root")
    if output_dir.exists() and any(path.name != "binding.json" for path in output_dir.iterdir()):
        raise FileExistsError("attempt already contains results; use a recorded new attempt")
    runtime = configure_runtime(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    ledger = output_dir / "ledger.jsonl"
    started, cpu_started = time.perf_counter(), time.process_time()
    _log(ledger, "start", recipe_id=recipe_id, loss_kind=loss_kind)
    try:
        common = protocol["neural_common"]
        sources = {Path(__file__).resolve(), Path(inspect.getfile(type(model))).resolve()}
        if explicit:
            sources.add(Path(inspect.getfile(type(store))).resolve())
        for name in ("features.py", "metric.py", "research.py"):
            path = Path(__file__).with_name(name)
            if path.is_file():
                sources.add(path)
        source_shas = {str(path.relative_to(ROOT)): _sha_file(path) for path in sorted(sources)}
        binding = (_validate_explicit_store(store, protocol, protocol_sha, split_source, split_sha, representation)
                   if explicit else _store_binding(store))
        if provenance is not None:
            binding["additional"] = dict(provenance)
        attempt_path = output_dir / "binding.json"
        if not attempt_path.exists():
            attempt_path = output_dir.parent / "binding.json"
        if attempt_path.exists():
            attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
            if attempt["recipe_id"] != recipe_id:
                raise ValueError("attempt binding belongs to another recipe")
            for source, digest in attempt["code_sha256"].items():
                source_path = (ROOT / source).resolve()
                if not source_path.is_relative_to(ROOT) or _sha_file(source_path) != digest:
                    raise ValueError("source changed after attempt binding")
            attempt_sha = _sha_file(attempt_path)
            supplied_sha = (provenance or {}).get("attempt_binding_sha256", attempt_sha)
            if supplied_sha != attempt_sha:
                raise ValueError("supplied attempt binding SHA differs from its file")
            binding["attempt_sha256"] = attempt_sha
        elif hasattr(store, "root"):
            raise ValueError("real fits require research.bind_attempt before training")
        if _sha_file(protocol_source) != protocol_sha or _sha_file(split_source) != split_sha:
            raise ValueError("protocol or split changed after it was read")
        initial_sha = state_sha256(model)
        torch.save({"model_state": _snapshot(model), "epoch": 0, "state_sha256": initial_sha}, output_dir / "initial.pt")
        orders = {str(epoch): epoch_order(fit_ids, epoch, protocol["protocol"]["seed"]) for epoch in range(1, common["epochs"] + 1)}
        _write_json(output_dir / "prefit.json", {
            "recipe_id": recipe_id, "protocol": protocol, "runtime": runtime,
            "loss_kind": loss_kind, "representation": representation,
            "protocol_path": str(protocol_source), "protocol_sha256": protocol_sha,
            "split_manifest_path": str(split_source), "split_manifest_sha256": split_sha,
            "code_sha256": source_shas, "coordinator_provenance": binding,
            "fit_ids": fit_ids, "tune_ids": tune_ids,
            "membership_sha256": hashlib.sha256(_json_bytes({"fit": fit_ids, "tune": tune_ids})).hexdigest(),
            "fit_weight_mean": np.asarray(store.weight_mean).tolist(),
            "epoch_orders": orders,
            "epoch_order_sha256": {epoch: hashlib.sha256(_json_bytes(order)).hexdigest() for epoch, order in orders.items()},
            "initial_state_sha256": initial_sha,
            "initial_file_sha256": _sha_file(output_dir / "initial.pt"),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "disk_free_bytes": shutil.disk_usage(output_dir).free,
            "authorization": "docs/methodology.md section 8; coordinator admits actual fit",
        })
        model.to(device)
        optimizer = make_optimizer(model, common)
        best = None
        history = []
        for epoch in range(1, common["epochs"] + 1):
            train_info = train_epoch(
                store, model, optimizer, orders[str(epoch)], device=device,
                batch_sequences=common["batch_sequences"], chunk_steps=common["chunk_steps"],
                expected_steps=protocol["data"]["sequence_length"], warmup_steps=protocol["data"]["warmup_steps"],
                gradient_norm_clip=common["gradient_norm_clip"], gradient_norm_type=common["gradient_norm_type"],
                loss_kind=loss_kind, representation=representation,
            )
            entry = {"epoch": epoch, "training": train_info}
            _log(ledger, "epoch_complete", **entry)
            if epoch in common["checkpoint_epochs"]:
                checkpoint_path = output_dir / f"epoch_{epoch:02d}.pt"
                weights_sha = state_sha256(model)
                torch.save({
                    "model_state": _snapshot(model), "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch, "state_sha256": weights_sha,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state_all(),
                }, checkpoint_path)
                model.eval()
                with torch.inference_mode():
                    predictor = predict_sequence_factory(model)
                    try:
                        predictor_provenance = dict(getattr(predictor, "provenance", {}))
                        scores = evaluate_callback(store, "tune", predictor, output_dir / f"tune_epoch_{epoch:02d}")
                    finally:
                        close = getattr(predictor, "close", None)
                        if callable(close):
                            close()
                if state_sha256(model) != weights_sha:
                    raise RuntimeError("evaluation mutated checkpoint weights or buffers")
                if scores.get("undefined_targets") or not np.isfinite(float(scores["wp"])):
                    raise ValueError("Tune WP is undefined; checkpoint cannot be ranked")
                candidate = {
                    "recipe_id": recipe_id, "epoch": epoch, "checkpoint": checkpoint_path.name,
                    "checkpoint_sha256": _sha_file(checkpoint_path), "state_sha256": weights_sha,
                    "tune": scores, "selection_part": "tune", "compare_opened": False,
                    "predictor_provenance": predictor_provenance,
                }
                entry["tune"] = scores
                _write_json(output_dir / f"tune_epoch_{epoch:02d}.json", candidate)
                _log(ledger, "tune_complete", **candidate)
                # Iteration is ascending: strictly greater keeps earliest on ties.
                if best is None or float(scores["wp"]) > float(best["tune"]["wp"]):
                    best = candidate
            history.append(entry)
        if best is None:
            raise RuntimeError("protocol produced no selectable checkpoint")
        selected_state = torch.load(output_dir / best["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(selected_state["model_state"])
        model.eval()
        if state_sha256(model) != best["state_sha256"]:
            raise RuntimeError("selected checkpoint reload changed weights")
        best["resources"] = {
            "wall_seconds": time.perf_counter() - started,
            "process_cpu_seconds": time.process_time() - cpu_started,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
        _write_json(output_dir / "history.json", history)
        _write_json(output_dir / "selected.json", best)
        _log(ledger, "completed", **best)
        return best
    except Exception as exc:
        _log(ledger, "failed", error_type=type(exc).__name__, error=str(exc),
             wall_seconds=time.perf_counter() - started,
             process_cpu_seconds=time.process_time() - cpu_started)
        raise

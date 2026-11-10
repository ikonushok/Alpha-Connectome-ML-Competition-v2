"""R4 paired rowwise encoders followed by the existing two-layer native GRU.

The grouped/flat pair tests an architectural grouping prior at near-equal
parameter count. It assumes no physical semantics or exchange symmetry.
Scaling, loss, checkpoint selection and scoring remain in the shared pipeline.
Imports/builds never read data. Real fitting requires coordinator freeze/review.

The encoder is a CPU Torch snapshot at inference; recurrence uses ONLY
research_gru.NativeGRUPredictor. This is a research backend, not a production
runtime claim. make_predictor gates each checkpoint on synthetic native parity
and attaches its receipt as .parity; the caller persists it in the R4 evidence.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .features import FEATURE_NAMES, TARGET_NAMES
from .research_groups import A_SLICE, GROUP_NAMES, I0_SLICE, I1_SLICE
from . import research_gru


INPUT_SIZE = len(FEATURE_NAMES)
PARITY_ATOL = research_gru.PARITY_ATOL
PARITY_RTOL = research_gru.PARITY_RTOL
PARAMETER_COUNTS = {"grouped": 77154, "flat": 77153}
ENCODER_PARAMETER_COUNTS = {"grouped": 17888, "flat": 17887}

# Canonical pre-data design for this single paired experiment. The coordinator
# binds this module and imported sources, the DLL, initial weights and shared
# training/scaler/split contracts in the common R4 protocol before either fit.
SPEC = {
    "experiment_id": "R4-ENCODER-GRU-PAIR",
    "recipe_ids": {"grouped": "R4-GROUP-GRU", "flat": "R4-FLAT-GRU"},
    "version": 1,
    "status": "design; pending common freeze/review and resource admission",
    "representation": "X0; canonical 112 through shared Fit-only per-feature scaler",
    "feature_names": FEATURE_NAMES,
    "group_names": GROUP_NAMES,
    "target_names": TARGET_NAMES,
    "grouped": {
        "equation": "concat(ReLU(L0(x[i0])), ReLU(L1(x[i1])), ReLU(La(x[a]))) -> ReLU(Lmix) -> GRU",
        "branch_dimensions": [[52, 48], [52, 48], [8, 16]],
        "mix_dimensions": [112, 112],
        "weight_sharing": "none; ordered i0/i1/a concatenation",
    },
    "flat": {"dimensions": [112, 79, 112], "activation": "ReLU after each affine"},
    "common": {
        "encoder_bias": True, "normalization": "none after shared X0 scaler",
        "dropout": 0.0, "context_steps": 0, "dtype": "float32; AMP/TF32 off",
        "recurrent_model": "unchanged ResearchGRU: input112, hidden64, layers2, head64->2",
        "state": "[2,batch,64], zero reset per sequence; every supplied row advances state",
        "output": "raw float32 [B,T,2]; shared scorer owns clipping",
        "input_scope": "current row only in encoder; no masks, targets, seq_ix or future input",
    },
    "initialization": {
        "seed": 17,
        "encoder": "private CPU Generator.manual_seed(seed); Kaiming uniform fan_in/ReLU; zero biases",
        "encoder_order": "grouped: i0,i1,a,mix; flat: hidden,mix",
        "gru": "ResearchGRU(seed) with its own private generator; bit-identical initial GRU/head in both arms",
        "ambient_rng": "unchanged CPU/CUDA RNG; constructors CPU only",
    },
    "training": {
        "implementation": "research_neural; no separate trainer",
        "memberships": "frozen research_wave2_split.json Fit512/Tune128/Compare256; Confirm768 closed",
        "seed": 17, "epochs": 10, "checkpoint_epochs": [1, 3, 6, 10],
        "batch_sequences": 8, "chunk_steps": 256, "sequence_steps": 20000,
        "tbptt": "shared trainer detaches carried state after each chunk; warmup/unscored rows advance state",
        "epoch_order": "shared epoch_order(ids, epoch, seed=17)",
        "loss": "shared weighted_mse: abs(clipped_target)/Fit_weight_mean, raw predictions, mean over scored rows and two targets",
        "optimizer": "AdamW lr=.001 betas=(.9,.999) eps=1e-8; amsgrad/foreach/fused=False",
        "weight_decay": "1e-4 only for ndim>=2 parameters; no bias decay",
        "scheduler": "none", "gradient_norm_clip": 1.0,
        "empty_mask": "advance state; skip optimizer and decay",
        "selection": "highest Tune mean Global WP at epochs1/3/6/10; tie -> earlier epoch; lock all R4 selections before Compare",
        "failure": "nonfinite or parity failure stops recipe; no automatic retuning",
    },
    "comparison": {
        "primary": "grouped vs flat encoder with the same GRU/scaler/training/split",
        "secondary": "each vs compatible plain GRU; each fixed 50/50 LightGBM blend vs LightGBM/GRU",
        "parameters": PARAMETER_COUNTS,
        "encoder_parameters": ENCODER_PARAMETER_COUNTS,
        "capacity_limit": "counts differ by one, but sparse width112 vs dense width79 changes expressivity and bottleneck; not a pure topology-only intervention",
        "other_limits": "single seed/recipe, development Compare; no physical, graph, exchange-symmetry or production-readiness claim",
    },
    "inference": "frozen CPU Torch rowwise encoder -> existing C++ AVX2 float32 GRU; fresh state each call",
    "parity": {"atol": PARITY_ATOL, "rtol": PARITY_RTOL, "steps": 20000},
    "cost": {
        "encoder_macs_per_row": {"grouped": 17664, "flat": 17696},
        "gru_and_head_macs_per_row": 58496,
        "weights_float32_bytes": {"grouped": 308616, "flat": 308612},
        "estimate_scope": "affine MACs only; neither wall time nor peak memory measured by these counts",
        "budget": "open by user instruction; coordinator headroom/watchdog/resource allocation required",
    },
}


class _RowEncoder(nn.Module):
    def __init__(self, seed: int, grouped: bool) -> None:
        super().__init__()
        self.grouped = grouped
        with torch.random.fork_rng(devices=[]):
            dimensions = ((52, 48), (52, 48), (8, 16)) if grouped else ((112, 79),)
            self.branches = nn.ModuleList(
                nn.Linear(i, o, device="cpu", dtype=torch.float32) for i, o in dimensions
            )
            self.mix = nn.Linear(112 if grouped else 79, 112,
                                 device="cpu", dtype=torch.float32)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for layer in (*self.branches, self.mix):
            nn.init.kaiming_uniform_(layer.weight, a=0, mode="fan_in",
                                    nonlinearity="relu", generator=generator)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.grouped:
            h = torch.cat([
                torch.relu(layer(x[..., columns]))
                for layer, columns in zip(self.branches, (I0_SLICE, I1_SLICE, A_SLICE), strict=True)
            ], dim=-1)
        else:
            h = torch.relu(self.branches[0](x))
        return torch.relu(self.mix(h))


class EncoderGRU(nn.Module):
    context_steps = 0
    input_size = INPUT_SIZE

    def __init__(self, seed: int = 17, grouped: bool = True) -> None:
        super().__init__()
        if type(grouped) is not bool:
            raise TypeError("grouped must be a bool")
        self.grouped = grouped
        self.initialization_seed = seed
        self.encoder = _RowEncoder(seed, grouped)
        self.recurrent = research_gru.ResearchGRU(seed)

    def initial_state(self, batch: int, device=None) -> torch.Tensor:
        return self.recurrent.initial_state(batch, device)

    def forward_chunk(self, x: torch.Tensor, state=None):
        if x.ndim != 3 or x.shape[-1] != INPUT_SIZE or x.dtype != torch.float32:
            raise ValueError("encoder GRU inputs must be float32 [batch,time,112]")
        if torch.is_autocast_enabled(x.device.type):
            raise ValueError("encoder GRU requires autocast disabled")
        return self.recurrent.forward_chunk(self.encoder(x), state)

    def forward(self, x: torch.Tensor, state=None):
        return self.forward_chunk(x, state)


def build_model(seed: int = 17, grouped: bool = True) -> EncoderGRU:
    """Both arms initialize the unchanged recurrent core from the same seed."""
    return EncoderGRU(seed=seed, grouped=grouped)


class NativeEncoderGRUPredictor:
    """Frozen encoder and GRU weights; explicit carry for row/chunk inference.

    ``device`` is intentionally not an inference device: like ResearchGRU,
    evaluation uses CPU and leaves the caller's training model untouched.
    """

    def __init__(self, model: EncoderGRU):
        if any(p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError("encoder GRU inference requires float32 weights")
        self.encoder = copy.deepcopy(model.encoder).cpu().eval().requires_grad_(False)
        self.native = research_gru.NativeGRUPredictor(model.recurrent)
        digest = hashlib.sha256()
        for name, value in model.state_dict().items():
            digest.update(name.encode("utf-8"))
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        self.provenance = {
            "backend": "CPU Torch encoder + existing C++ AVX2 GRU",
            "variant": "grouped" if model.grouped else "flat",
            "parameter_sha256": digest.hexdigest(),
            "native": self.native.provenance,
        }

    def close(self):
        self.native.close()

    def forward_chunk(self, x: np.ndarray, state=None):
        values = np.asarray(x)
        if values.dtype != np.float32 or values.ndim != 2 or values.shape[1] != INPUT_SIZE:
            raise ValueError("scaled input must be float32 [time,112]")
        if not np.isfinite(values).all():
            raise ValueError("encoder GRU input must be finite")
        with torch.inference_mode():
            encoded = self.encoder(torch.tensor(values)).numpy()
        output, next_state = self.native.forward_chunk(encoded, state)
        if not np.isfinite(output).all() or not np.isfinite(next_state).all():
            raise FloatingPointError("nonfinite encoder GRU output/state")
        return output, next_state

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward_chunk(x)[0]


def make_predictor(model: EncoderGRU, device=None) -> NativeEncoderGRUPredictor:
    """Gate the actual checkpoint; coordinator persists .parity in R4 evidence."""
    predictor = NativeEncoderGRUPredictor(model)
    try:
        predictor.parity = _check_synthetic_parity(model, predictor, steps=20000)
        return predictor
    except BaseException:
        predictor.close()
        raise


def check_synthetic_parity(model: EncoderGRU, steps: int = 20000) -> dict:
    """No data or file writes; check initial/selected weights on actual device."""
    predictor = NativeEncoderGRUPredictor(model)
    try:
        return _check_synthetic_parity(model, predictor, steps=steps)
    finally:
        predictor.close()


def _check_synthetic_parity(model, predictor, *, steps):
    if steps < 257:
        raise ValueError("parity requires at least 257 rows")
    rng = np.random.default_rng(104729)
    values = rng.normal(size=(steps, INPUT_SIZE)).astype(np.float32)
    values[::257] *= np.float32(16)
    values[99:103] = 0
    boundaries = sorted({0, 1, 98, 99, 100, *range(256, steps, 256), steps})
    was_training = model.training
    errors = {}

    def compare(name, actual, reference):
        np.testing.assert_allclose(actual, reference, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        errors[name] = float(np.max(np.abs(actual - reference)))

    try:
        model.eval()
        device = next(model.parameters()).device
        with torch.inference_mode():
            x = torch.tensor(values[None], device=device)
            full, full_state = model.forward_chunk(x)
            reference = full[0].cpu().numpy()
            reference_state = full_state[:, 0].cpu().numpy()
            parts, state = [], None
            for lo, hi in zip(boundaries[:-1], boundaries[1:]):
                part, state = model.forward_chunk(x[:, lo:hi], state)
                parts.append(part)
            compare("torch_chunk_output", torch.cat(parts, dim=1)[0].cpu().numpy(), reference)
            compare("torch_chunk_state", state[:, 0].cpu().numpy(), reference_state)
            prefix, _ = model.forward_chunk(x[:, :99])
            compare("torch_causal_prefix", prefix[0].cpu().numpy(), reference[:99])
        started = time.perf_counter()
        native, native_state = predictor.forward_chunk(values)
        native_seconds = time.perf_counter() - started
        compare("native_full_output", native, reference)
        compare("native_full_state", native_state, reference_state)
        parts, state = [], None
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            part, state = predictor.forward_chunk(values[lo:hi], state)
            parts.append(part)
        compare("native_chunk_output", np.concatenate(parts), native)
        compare("native_chunk_state", state, native_state)
        rows, state = [], None
        for row in values:
            part, state = predictor.forward_chunk(row[None], state)
            rows.append(part)
        compare("native_row_output", np.concatenate(rows), native)
        compare("native_row_state", state, native_state)
        compare("native_reset_causal_prefix", predictor(values[:99]), native[:99])
        compare("native_reset_chunk_prefix", predictor(values[:257]), native[:257])
        return {
            "kind": "synthetic_only_encoder_native_gru_parity", "steps": steps,
            "variant": predictor.provenance["variant"],
            "reference_device": str(device), "dtype": "float32",
            "atol": PARITY_ATOL, "rtol": PARITY_RTOL,
            "checks": "full/chunk/row outputs+state; reset; warmup; causal prefixes passed",
            "max_abs_errors": errors,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "parameter_sha256": predictor.provenance["parameter_sha256"],
            "python_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "library_sha256": predictor.native.provenance["build"]["library_sha256"],
            "torch_version": str(torch.__version__), "numpy_version": np.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "native_full_sequence_seconds": native_seconds,
            "timing_scope": "one synthetic sequence including encoder; excludes scaling/data/scoring I/O; not a platform benchmark",
            "scope": "synthetic numerical contracts only; no quality/real-data/runtime-readiness claim",
        }
    finally:
        model.train(was_training)

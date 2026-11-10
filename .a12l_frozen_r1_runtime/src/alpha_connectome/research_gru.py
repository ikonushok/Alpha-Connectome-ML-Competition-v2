"""Exact W1-GRU training model and the single native inference core.

The caller supplies already-scaled X0 in canonical feature order. Neither the
model nor predictor accepts a score mask: warmup and unscored rows update state.
Native inference always runs on CPU; ``device`` is accepted for trainer API
compatibility and never changes the caller's training model/device.

Parity thresholds fixed before data evaluation: atol=2e-5, rtol=2e-4 for raw
outputs AND hidden states. Different float32 reduction order and libm sigmoid/
tanh preclude bit equality with Torch BLAS/cuDNN. These are numerical contract
limits, not a claim of model quality; recheck every selected trained checkpoint.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import time
import weakref

import numpy as np
import torch
from torch import nn

INPUT_SIZE = 112
HIDDEN_SIZE = 64
NUM_LAYERS = 2
PARAMETER_COUNT = 59266
RESIDUAL_INPUT_SIZE = 120
RESIDUAL_HIDDEN_SIZE = 32
RESIDUAL_NUM_LAYERS = 2
RESIDUAL_PARAMETER_COUNT = 21153
PARITY_ATOL = 2e-5
PARITY_RTOL = 2e-4
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIBRARY = ROOT / "artifacts/runs/research_20261101/W1-GRU/native/research_gru.dll"
GENERIC_LIBRARY = ROOT / "artifacts/runs/native_gru_v2_20261103/native_gru_v2.dll"
PARITY_EVIDENCE_DIR = DEFAULT_LIBRARY.parent / "parity"
GENERIC_PARITY_EVIDENCE_DIR = GENERIC_LIBRARY.parent / "parity"
GENERIC_SHAPES = frozenset({
    (112, 64, 2, 2),
    (120, 32, 2, 1),
    (112, 96, 2, 2),
    (448, 64, 2, 2),
})
PARAMETER_NAMES = tuple(
    f"gru.{name}_l{layer}"
    for layer in range(NUM_LAYERS)
    for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
) + ("head.weight", "head.bias")
LEGACY_SOURCE_SHA256 = "f337f17c1c2629587a18ace42a5719a9a3ded00cc8985b924a6eacd30cb06887"
LEGACY_LIBRARY_SHA256 = "60cf2b2c3fdf7681bb7bded1f99717a0170d9c036908cafe92c115edc0c1d2bc"


class ResearchGRU(nn.Module):
    """Training uses torch.nn.GRU; evaluation uses NativeGRUPredictor."""

    context_steps = 0

    def __init__(self, seed: int = 17) -> None:
        super().__init__()
        # Constructors have their own random initialization. Restore global RNG
        # and overwrite every parameter with the recipe's dedicated generator.
        with torch.random.fork_rng(devices=[]):
            self.gru = nn.GRU(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, batch_first=True,
                              bias=True, dropout=0.0, bidirectional=False,
                              device="cpu", dtype=torch.float32)
            self.head = nn.Linear(HIDDEN_SIZE, 2, bias=True,
                                  device="cpu", dtype=torch.float32)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        bound = HIDDEN_SIZE ** -0.5
        with torch.no_grad():
            for layer in range(NUM_LAYERS):
                for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                    getattr(self.gru, f"{name}_l{layer}").uniform_(
                        -bound, bound, generator=generator
                    )
            nn.init.xavier_uniform_(self.head.weight, gain=1.0, generator=generator)
            self.head.bias.zero_()

    def initial_state(self, batch: int, device=None) -> torch.Tensor:
        if batch <= 0:
            raise ValueError("batch must be positive")
        return torch.zeros(NUM_LAYERS, batch, HIDDEN_SIZE, dtype=torch.float32,
                           device=device if device is not None else self.head.weight.device)

    def forward_chunk(self, x: torch.Tensor, state=None):
        if x.ndim != 3 or x.shape[2] != INPUT_SIZE or x.dtype != torch.float32:
            raise ValueError("x must be float32 [batch, steps, 112]")
        if state is None:
            state = self.initial_state(x.shape[0], x.device)
        if state.shape != (NUM_LAYERS, x.shape[0], HIDDEN_SIZE):
            raise ValueError("state must have shape [2, batch, 64]")
        if state.dtype != torch.float32 or state.device != x.device:
            raise ValueError("state must have the same float32 dtype/device as x")
        if x.shape[1] == 0:
            return x.new_empty((x.shape[0], 0, 2)), state
        output, state = self.gru(x, state)
        return self.head(output), state

    def forward(self, x: torch.Tensor, state=None):
        return self.forward_chunk(x, state)


def build_model(seed: int = 17) -> ResearchGRU:
    return ResearchGRU(seed)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parameters(model: ResearchGRU) -> np.ndarray:
    if not isinstance(model, ResearchGRU):
        raise TypeError("native inference requires the fixed W1-GRU ResearchGRU")
    parameters = dict(model.named_parameters())
    if tuple(parameters) != PARAMETER_NAMES:
        raise ValueError("unexpected parameter order for native ABI")
    if any(p.dtype != torch.float32 for p in parameters.values()):
        raise ValueError("native weights must be float32; no implicit dtype fallback")
    packed = np.concatenate([
        parameters[name].detach().cpu().contiguous().numpy().reshape(-1)
        for name in PARAMETER_NAMES
    ])
    if packed.size != PARAMETER_COUNT or not np.isfinite(packed).all():
        raise ValueError("invalid native weights")
    return packed


def _validate_native_build(library: Path, metadata: dict) -> None:
    if metadata["library_sha256"] != _sha256(library):
        raise ValueError("native DLL hash differs from build provenance")
    builder = ROOT / "scripts/build_research_gru.py"
    if metadata["builder_sha256"] != _sha256(builder):
        raise ValueError("native builder changed: rebuild the DLL")
    current_source = _sha256(Path(__file__).with_name("native_gru.cpp"))
    if metadata["source_sha256"] == current_source:
        return
    legacy_default = (
        library == DEFAULT_LIBRARY.resolve()
        and metadata["source_sha256"] == LEGACY_SOURCE_SHA256
        and metadata["library_sha256"] == LEGACY_LIBRARY_SHA256
    )
    if not legacy_default:
        raise ValueError("native source changed: rebuild the DLL")


def _residual_parameters(model) -> np.ndarray:
    from .research_residual import ResidualGRU

    if not isinstance(model, ResidualGRU):
        raise TypeError("native residual inference requires the fixed ResidualGRU")
    parameters = dict(model.named_parameters())
    if tuple(parameters) != PARAMETER_NAMES:
        raise ValueError("unexpected residual parameter order for native ABI")
    if any(p.dtype != torch.float32 for p in parameters.values()):
        raise ValueError("native residual weights must be float32")
    packed = np.concatenate([
        parameters[name].detach().cpu().contiguous().numpy().reshape(-1)
        for name in PARAMETER_NAMES
    ])
    if packed.size != RESIDUAL_PARAMETER_COUNT or not np.isfinite(packed).all():
        raise ValueError("invalid native residual weights")
    return packed


class NativeGRUPredictor:
    """Immutable weight snapshot. __call__ always starts a new sequence.

    ``forward_chunk(x, state)`` returns a fresh state [2,64] without changing
    its input. It is the same C++ transition used by full-sequence inference.
    No target, mask, sequence ID, or future-input preprocessing enters the core.
    """

    def __init__(self, model: ResearchGRU, library: Path | str = DEFAULT_LIBRARY):
        library = Path(library).resolve()
        metadata_path = library.with_suffix(".build.json")
        if not library.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                "Build the native core first: .venv/Scripts/python.exe "
                "scripts/build_research_gru.py"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        _validate_native_build(library, metadata)
        self._library = ctypes.CDLL(str(library))
        lib = self._library
        for name in ("ac_gru_abi_version", "ac_gru_parameter_count", "ac_gru_supported_cpu"):
            getattr(lib, name).argtypes = []
            getattr(lib, name).restype = ctypes.c_int
        if lib.ac_gru_abi_version() != 1 or lib.ac_gru_parameter_count() != PARAMETER_COUNT:
            raise ValueError("incompatible native ABI")
        if not lib.ac_gru_supported_cpu():
            raise RuntimeError("the native core requires AVX2 and OS AVX support")
        ptr = ctypes.POINTER(ctypes.c_float)
        lib.ac_gru_create.argtypes = [ptr, ctypes.c_int64]
        lib.ac_gru_create.restype = ctypes.c_void_p
        lib.ac_gru_destroy.argtypes = [ctypes.c_void_p]
        lib.ac_gru_destroy.restype = None
        lib.ac_gru_run.argtypes = [ctypes.c_void_p, ptr, ctypes.c_int64, ptr, ptr]
        lib.ac_gru_run.restype = ctypes.c_int
        self._run_hidden = getattr(lib, "ac_gru_run_hidden", None)
        if self._run_hidden is not None:
            self._run_hidden.argtypes = [
                ctypes.c_void_p, ptr, ctypes.c_int64, ptr, ptr, ptr
            ]
            self._run_hidden.restype = ctypes.c_int
        packed = _parameters(model)
        self._handle = lib.ac_gru_create(packed.ctypes.data_as(ptr), packed.size)
        if not self._handle:
            raise RuntimeError("native model allocation failed")
        self._finalizer = weakref.finalize(self, lib.ac_gru_destroy, self._handle)
        self.provenance = {
            "backend": "C++ AVX2 CPU float32", "abi": 1,
            "parameter_sha256": hashlib.sha256(packed.tobytes()).hexdigest(),
            "build": metadata,
            "parity_atol": PARITY_ATOL, "parity_rtol": PARITY_RTOL,
        }

    def close(self):
        self._finalizer()

    def forward_chunk(self, x: np.ndarray, state: np.ndarray | None = None):
        if not self._finalizer.alive:
            raise RuntimeError("native predictor is closed")
        x = np.asarray(x)
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != INPUT_SIZE:
            raise ValueError("native input must be float32 [steps, 112]")
        if not np.isfinite(x).all():
            raise ValueError("native input must be finite")
        x = np.ascontiguousarray(x)
        if state is None:
            next_state = np.zeros((NUM_LAYERS, HIDDEN_SIZE), dtype=np.float32)
        else:
            state = np.asarray(state)
            if state.shape != (NUM_LAYERS, HIDDEN_SIZE) or state.dtype != np.float32:
                raise ValueError("native state must be float32 [2,64]")
            if not np.isfinite(state).all():
                raise ValueError("native state must be finite")
            next_state = np.array(state, dtype=np.float32, order="C", copy=True)
        output = np.empty((len(x), 2), dtype=np.float32)
        ptr = ctypes.POINTER(ctypes.c_float)
        status = self._library.ac_gru_run(
            self._handle, x.ctypes.data_as(ptr), len(x),
            next_state.ctypes.data_as(ptr), output.ctypes.data_as(ptr),
        )
        if status:
            raise RuntimeError(f"native GRU failed with status {status}")
        return output, next_state

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward_chunk(x)[0]

    def forward_hidden_chunk(self, x: np.ndarray, state: np.ndarray | None = None):
        """Return output, top-layer hidden for every row, and final recurrent state."""
        if self._run_hidden is None:
            raise RuntimeError("this native build predates the hidden-output ABI")
        if not self._finalizer.alive:
            raise RuntimeError("native predictor is closed")
        x = np.asarray(x)
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != INPUT_SIZE:
            raise ValueError("native input must be float32 [steps, 112]")
        if not np.isfinite(x).all():
            raise ValueError("native input must be finite")
        x = np.ascontiguousarray(x)
        if state is None:
            next_state = np.zeros((NUM_LAYERS, HIDDEN_SIZE), dtype=np.float32)
        else:
            state = np.asarray(state)
            if state.shape != (NUM_LAYERS, HIDDEN_SIZE) or state.dtype != np.float32:
                raise ValueError("native state must be float32 [2,64]")
            if not np.isfinite(state).all():
                raise ValueError("native state must be finite")
            next_state = np.array(state, dtype=np.float32, order="C", copy=True)
        output = np.empty((len(x), 2), dtype=np.float32)
        hidden = np.empty((len(x), HIDDEN_SIZE), dtype=np.float32)
        ptr = ctypes.POINTER(ctypes.c_float)
        status = self._run_hidden(
            self._handle, x.ctypes.data_as(ptr), len(x),
            next_state.ctypes.data_as(ptr), output.ctypes.data_as(ptr),
            hidden.ctypes.data_as(ptr),
        )
        if status:
            raise RuntimeError(f"native GRU hidden run failed with status {status}")
        return output, hidden, next_state


class NativeResidualGRUPredictor:
    """Native immutable snapshot of one fixed R32 correction head."""

    def __init__(self, model, library: Path | str = DEFAULT_LIBRARY):
        library = Path(library).resolve()
        metadata_path = library.with_suffix(".build.json")
        if not library.is_file() or not metadata_path.is_file():
            raise FileNotFoundError("build the extended native GRU core first")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        _validate_native_build(library, metadata)
        self._library = ctypes.CDLL(str(library))
        lib = self._library
        if not hasattr(lib, "ac_gru_r32_create"):
            raise ValueError("native build predates the R32 ABI")
        for name in ("ac_gru_supported_cpu", "ac_gru_r32_parameter_count"):
            getattr(lib, name).argtypes = []
            getattr(lib, name).restype = ctypes.c_int
        if lib.ac_gru_r32_parameter_count() != RESIDUAL_PARAMETER_COUNT:
            raise ValueError("incompatible native residual ABI")
        if not lib.ac_gru_supported_cpu():
            raise RuntimeError("the native core requires AVX2 and OS AVX support")
        ptr = ctypes.POINTER(ctypes.c_float)
        lib.ac_gru_r32_create.argtypes = [ptr, ctypes.c_int64]
        lib.ac_gru_r32_create.restype = ctypes.c_void_p
        lib.ac_gru_r32_destroy.argtypes = [ctypes.c_void_p]
        lib.ac_gru_r32_destroy.restype = None
        lib.ac_gru_r32_run.argtypes = [ctypes.c_void_p, ptr, ctypes.c_int64, ptr, ptr]
        lib.ac_gru_r32_run.restype = ctypes.c_int
        packed = _residual_parameters(model)
        self._handle = lib.ac_gru_r32_create(packed.ctypes.data_as(ptr), packed.size)
        if not self._handle:
            raise RuntimeError("native residual model allocation failed")
        self._finalizer = weakref.finalize(self, lib.ac_gru_r32_destroy, self._handle)
        self.provenance = {
            "backend": "C++ AVX2 CPU float32", "abi": 1,
            "parameter_sha256": hashlib.sha256(packed.tobytes()).hexdigest(),
            "build": metadata, "parity_atol": PARITY_ATOL, "parity_rtol": PARITY_RTOL,
        }

    def close(self):
        self._finalizer()

    def forward_chunk(self, x: np.ndarray, state: np.ndarray | None = None):
        if not self._finalizer.alive:
            raise RuntimeError("native residual predictor is closed")
        x = np.asarray(x)
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != RESIDUAL_INPUT_SIZE:
            raise ValueError("native residual input must be float32 [steps,120]")
        if not np.isfinite(x).all():
            raise ValueError("native residual input must be finite")
        x = np.ascontiguousarray(x)
        if state is None:
            next_state = np.zeros(
                (RESIDUAL_NUM_LAYERS, RESIDUAL_HIDDEN_SIZE), dtype=np.float32
            )
        else:
            state = np.asarray(state)
            expected = (RESIDUAL_NUM_LAYERS, RESIDUAL_HIDDEN_SIZE)
            if state.shape != expected or state.dtype != np.float32:
                raise ValueError("native residual state must be float32 [2,32]")
            if not np.isfinite(state).all():
                raise ValueError("native residual state must be finite")
            next_state = np.array(state, dtype=np.float32, order="C", copy=True)
        output = np.empty((len(x), 1), dtype=np.float32)
        ptr = ctypes.POINTER(ctypes.c_float)
        status = self._library.ac_gru_r32_run(
            self._handle, x.ctypes.data_as(ptr), len(x),
            next_state.ctypes.data_as(ptr), output.ctypes.data_as(ptr),
        )
        if status:
            raise RuntimeError(f"native residual GRU failed with status {status}")
        return output, next_state

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward_chunk(x)[0]


def _generic_model_shape(model) -> tuple[int, int, int, int]:
    gru, head = getattr(model, "gru", None), getattr(model, "head", None)
    if not isinstance(gru, nn.GRU) or not isinstance(head, nn.Linear):
        raise TypeError("generic native inference requires torch GRU+Linear modules")
    shape = (int(gru.input_size), int(gru.hidden_size), int(gru.num_layers),
             int(head.out_features))
    if shape not in GENERIC_SHAPES:
        raise ValueError(f"GRU shape is outside the frozen native v2 set: {shape}")
    if (head.in_features != gru.hidden_size or not gru.batch_first or not gru.bias
            or gru.bidirectional or float(gru.dropout) != 0.0 or head.bias is None):
        raise ValueError("native v2 requires biased unidirectional batch-first GRU+Linear")
    return shape


def _generic_parameter_names(layers: int) -> tuple[str, ...]:
    return tuple(
        f"gru.{name}_l{layer}"
        for layer in range(layers)
        for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
    ) + ("head.weight", "head.bias")


def _generic_parameter_count(shape: tuple[int, int, int, int]) -> int:
    input_size, hidden_size, layers, output_size = shape
    if layers != 2 or shape not in GENERIC_SHAPES:
        raise ValueError("unsupported native v2 shape")
    return (3 * hidden_size * input_size + 9 * hidden_size * hidden_size
            + 12 * hidden_size + output_size * hidden_size + output_size)


def _generic_parameters(model) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    shape = _generic_model_shape(model)
    names = _generic_parameter_names(shape[2])
    parameters = dict(model.named_parameters())
    if tuple(parameters) != names:
        raise ValueError("unexpected parameter order for native v2 ABI")
    if any(parameter.dtype != torch.float32 for parameter in parameters.values()):
        raise ValueError("native v2 weights must be float32")
    packed = np.concatenate([
        parameters[name].detach().cpu().contiguous().numpy().reshape(-1)
        for name in names
    ])
    if packed.size != _generic_parameter_count(shape) or not np.isfinite(packed).all():
        raise ValueError("invalid native v2 weights")
    return packed, shape


class NativeParameterizedGRUPredictor:
    """Immutable v2 snapshot for one of the four frozen GRU+Linear shapes."""

    def __init__(self, model, library: Path | str = GENERIC_LIBRARY):
        library = Path(library).resolve()
        metadata_path = library.with_suffix(".build.json")
        if not library.is_file() or not metadata_path.is_file():
            raise FileNotFoundError("build the versioned native GRU v2 core first")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        _validate_native_build(library, metadata)
        packed, shape = _generic_parameters(model)
        self.input_size, self.hidden_size, self.num_layers, self.output_size = shape
        self._library = ctypes.CDLL(str(library))
        lib = self._library
        required = (
            "ac_gru_v2_abi_version", "ac_gru_v2_parameter_count",
            "ac_gru_v2_create", "ac_gru_v2_destroy", "ac_gru_v2_run",
            "ac_gru_v2_run_hidden", "ac_gru_supported_cpu",
        )
        if any(not hasattr(lib, name) for name in required):
            raise ValueError("native build predates the parameterized v2 ABI")
        lib.ac_gru_v2_abi_version.argtypes = []
        lib.ac_gru_v2_abi_version.restype = ctypes.c_int
        lib.ac_gru_v2_parameter_count.argtypes = [ctypes.c_int] * 4
        lib.ac_gru_v2_parameter_count.restype = ctypes.c_int64
        lib.ac_gru_supported_cpu.argtypes = []
        lib.ac_gru_supported_cpu.restype = ctypes.c_int
        if lib.ac_gru_v2_abi_version() != 2:
            raise ValueError("incompatible native v2 ABI")
        if lib.ac_gru_v2_parameter_count(*shape) != packed.size:
            raise ValueError("native v2 parameter count differs")
        if not lib.ac_gru_supported_cpu():
            raise RuntimeError("the native core requires AVX2 and OS AVX support")
        ptr = ctypes.POINTER(ctypes.c_float)
        lib.ac_gru_v2_create.argtypes = [ptr, ctypes.c_int64, *([ctypes.c_int] * 4)]
        lib.ac_gru_v2_create.restype = ctypes.c_void_p
        lib.ac_gru_v2_destroy.argtypes = [ctypes.c_void_p]
        lib.ac_gru_v2_destroy.restype = None
        lib.ac_gru_v2_run.argtypes = [ctypes.c_void_p, ptr, ctypes.c_int64, ptr, ptr]
        lib.ac_gru_v2_run.restype = ctypes.c_int
        lib.ac_gru_v2_run_hidden.argtypes = [
            ctypes.c_void_p, ptr, ctypes.c_int64, ptr, ptr, ptr,
        ]
        lib.ac_gru_v2_run_hidden.restype = ctypes.c_int
        self._handle = lib.ac_gru_v2_create(
            packed.ctypes.data_as(ptr), packed.size, *shape,
        )
        if not self._handle:
            raise RuntimeError("native v2 model allocation failed")
        self._finalizer = weakref.finalize(self, lib.ac_gru_v2_destroy, self._handle)
        self.provenance = {
            "backend": "single C++ AVX2 CPU float32 core", "abi": 2,
            "shape": list(shape),
            "parameter_sha256": hashlib.sha256(packed.tobytes()).hexdigest(),
            "build": metadata, "parity_atol": PARITY_ATOL, "parity_rtol": PARITY_RTOL,
        }
        self.parity = None

    def close(self):
        self._finalizer()

    def _inputs(self, x, state):
        if not self._finalizer.alive:
            raise RuntimeError("native v2 predictor is closed")
        values = np.asarray(x)
        if (values.dtype != np.float32 or values.ndim != 2
                or values.shape[1] != self.input_size or not np.isfinite(values).all()):
            raise ValueError(
                f"native v2 input must be finite float32 [steps,{self.input_size}]"
            )
        values = np.ascontiguousarray(values)
        if state is None:
            next_state = np.zeros((self.num_layers, self.hidden_size), np.float32)
        else:
            state = np.asarray(state)
            if (state.shape != (self.num_layers, self.hidden_size)
                    or state.dtype != np.float32 or not np.isfinite(state).all()):
                raise ValueError("native v2 state shape/dtype/values differ")
            next_state = np.array(state, dtype=np.float32, order="C", copy=True)
        return values, next_state

    def forward_chunk(self, x: np.ndarray, state: np.ndarray | None = None):
        values, next_state = self._inputs(x, state)
        output = np.empty((len(values), self.output_size), np.float32)
        ptr = ctypes.POINTER(ctypes.c_float)
        status = self._library.ac_gru_v2_run(
            self._handle, values.ctypes.data_as(ptr), len(values),
            next_state.ctypes.data_as(ptr), output.ctypes.data_as(ptr),
        )
        if status:
            raise RuntimeError(f"native v2 GRU failed with status {status}")
        return output, next_state

    def forward_hidden_chunk(self, x: np.ndarray, state: np.ndarray | None = None):
        values, next_state = self._inputs(x, state)
        output = np.empty((len(values), self.output_size), np.float32)
        hidden = np.empty((len(values), self.hidden_size), np.float32)
        ptr = ctypes.POINTER(ctypes.c_float)
        status = self._library.ac_gru_v2_run_hidden(
            self._handle, values.ctypes.data_as(ptr), len(values),
            next_state.ctypes.data_as(ptr), output.ctypes.data_as(ptr),
            hidden.ctypes.data_as(ptr),
        )
        if status:
            raise RuntimeError(f"native v2 hidden GRU failed with status {status}")
        return output, hidden, next_state

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.forward_chunk(x)[0]


def _check_generic_synthetic_parity(model, predictor, *, steps: int) -> dict:
    if steps < 257:
        raise ValueError("parity requires at least 257 steps")
    input_size, hidden_size, layers, output_size = _generic_model_shape(model)
    rng = np.random.default_rng(104729 + input_size + hidden_size)
    x = rng.normal(0.0, 1.0, (steps, input_size)).astype(np.float32)
    x[::257] *= np.float32(16.0)
    x[99:103] = 0.0
    boundaries = sorted(set((0, 99, *range(256, steps, 256), steps)))
    was_training = model.training
    try:
        model.eval()
        device = model.head.weight.device
        with torch.inference_mode():
            torch_x = torch.from_numpy(x[None]).to(device)
            reference, reference_state = model.forward_chunk(torch_x)
            parts, carry = [], None
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                part, carry = model.forward_chunk(torch_x[:, left:right], carry)
                parts.append(part)
            chunked = torch.cat(parts, dim=1)[0].cpu().numpy()
            chunked_state = carry[:, 0].cpu().numpy()
        reference = reference[0].cpu().numpy()
        reference_state = reference_state[:, 0].cpu().numpy()
        started = time.perf_counter()
        actual, actual_state = predictor.forward_chunk(x)
        native_seconds = time.perf_counter() - started
        np.testing.assert_allclose(actual, reference, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        np.testing.assert_allclose(
            actual_state, reference_state, atol=PARITY_ATOL, rtol=PARITY_RTOL,
        )
        np.testing.assert_allclose(actual, chunked, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        np.testing.assert_allclose(
            actual_state, chunked_state, atol=PARITY_ATOL, rtol=PARITY_RTOL,
        )
        pieces, carry = [], None
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            part, carry = predictor.forward_chunk(x[left:right], carry)
            pieces.append(part)
        np.testing.assert_array_equal(np.concatenate(pieces), actual)
        np.testing.assert_array_equal(carry, actual_state)
        np.testing.assert_array_equal(predictor(x[:99]), actual[:99])
        _, hidden, hidden_state = predictor.forward_hidden_chunk(x)
        if (hidden.shape != (steps, hidden_size) or hidden.dtype != np.float32
                or not np.isfinite(hidden).all()):
            raise ValueError("invalid native v2 hidden stream")
        np.testing.assert_array_equal(hidden_state, actual_state)
        return {
            "status": "passed", "kind": "synthetic_native_v2_parity",
            "shape": [input_size, hidden_size, layers, output_size], "steps": steps,
            "atol": PARITY_ATOL, "rtol": PARITY_RTOL,
            "output_max_abs_error": float(np.max(np.abs(actual - reference))),
            "state_max_abs_error": float(np.max(np.abs(actual_state - reference_state))),
            "chunked_output_max_abs_error": float(np.max(np.abs(actual - chunked))),
            "chunked_state_max_abs_error": float(np.max(np.abs(actual_state - chunked_state))),
            "full_chunk_warmup_reset_causal": "pass",
            "native_seconds": native_seconds,
            "reference_device": str(device), "torch_version": str(torch.__version__),
            "numpy_version": np.__version__,
            "parameter_sha256": predictor.provenance["parameter_sha256"],
            "library_sha256": predictor.provenance["build"]["library_sha256"],
            "python_source_sha256": _sha256(Path(__file__)),
            "native_build": predictor.provenance["build"],
        }
    finally:
        model.train(was_training)


def check_generic_synthetic_parity(
    model, *, library: Path | str = GENERIC_LIBRARY, steps: int = 20_000,
) -> dict:
    predictor = NativeParameterizedGRUPredictor(model, library=library)
    try:
        return _check_generic_synthetic_parity(model, predictor, steps=steps)
    finally:
        predictor.close()


def make_generic_predictor(
    model, *, library: Path | str = GENERIC_LIBRARY, parity_steps: int = 20_000,
) -> NativeParameterizedGRUPredictor:
    """Parity-gate an actual checkpoint and return the single native v2 core."""
    predictor = NativeParameterizedGRUPredictor(model, library=library)
    try:
        result = _check_generic_synthetic_parity(model, predictor, steps=parity_steps)
        directory = Path(GENERIC_PARITY_EVIDENCE_DIR).resolve()
        if not directory.is_relative_to(ROOT):
            raise ValueError("generic parity evidence must remain in this repository")
        directory.mkdir(parents=True, exist_ok=True)
        identity = hashlib.sha256(json.dumps({
            key: result[key] for key in (
                "shape", "parameter_sha256", "library_sha256",
                "python_source_sha256", "reference_device", "torch_version",
                "atol", "rtol", "steps",
            )
        }, sort_keys=True).encode()).hexdigest()
        path = directory / f"{identity}.json"
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            volatile = {
                "native_seconds",
                "output_max_abs_error",
                "state_max_abs_error",
                "chunked_output_max_abs_error",
                "chunked_state_max_abs_error",
            }
            previous_stable = {
                key: value for key, value in previous.items() if key not in volatile
            }
            result_stable = {
                key: value for key, value in result.items() if key not in volatile
            }
            if (set(previous) != set(result)
                    or not volatile <= set(previous)
                    or previous_stable != result_stable):
                raise ValueError("existing generic parity evidence differs")
            result = previous
        else:
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
        predictor.parity = result
        predictor.provenance["parity_evidence"] = str(path)
        predictor.provenance["parity_evidence_sha256"] = _sha256(path)
        return predictor
    except BaseException:
        predictor.close()
        raise


def make_predictor(model: ResearchGRU, device=None,
                   library: Path | str = DEFAULT_LIBRARY) -> NativeGRUPredictor:
    """Export and parity-gate the checkpoint BEFORE Tune/Compare can consume it.

    A full 20k synthetic reference is computed on the model's actual device.
    Successful evidence is immutable, bound to weight/DLL/code hashes, and kept
    in this recipe's native directory. Repeated creation rechecks the weights.
    """
    predictor = NativeGRUPredictor(model, library=library)
    try:
        result = _check_synthetic_parity(model, predictor, steps=20000)
        parity_dir = Path(PARITY_EVIDENCE_DIR).resolve()
        if not parity_dir.is_relative_to(ROOT):
            raise ValueError("parity evidence must remain in this repository")
        parity_dir.mkdir(parents=True, exist_ok=True)
        identity = hashlib.sha256(json.dumps({
            key: result[key] for key in (
                "parameter_sha256", "library_sha256", "python_source_sha256",
                "reference_device", "torch_version", "atol", "rtol",
            )
        }, sort_keys=True).encode()).hexdigest()
        path = parity_dir / f"{identity}.json"
        try:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        except FileExistsError:
            previous = json.loads(path.read_text(encoding="utf-8"))
            if any(previous.get(key) != result[key] for key in (
                "parameter_sha256", "library_sha256", "python_source_sha256",
                "reference_device", "torch_version", "atol", "rtol", "steps",
            )):
                raise ValueError("existing parity evidence does not match this checkpoint")
        predictor.provenance["parity_evidence"] = str(path)
        predictor.provenance["parity_evidence_sha256"] = _sha256(path)
        predictor.parity = result
        return predictor
    except BaseException:
        predictor.close()
        raise


def check_synthetic_parity(model: ResearchGRU, *, steps: int = 20000,
                           library: Path | str = DEFAULT_LIBRARY) -> dict:
    """Verify actual init/checkpoint weights before data evaluation; no data I/O.

    Reference is the same torch model used in training, on its current device.
    This does not change parameters, RNG, training mode, or thread settings.
    The fixed synthetic input includes large pulses and a zero-input segment.
    Exceptions are hard failures; tolerance is never fitted to observations.
    """
    predictor = NativeGRUPredictor(model, library=library)
    try:
        return _check_synthetic_parity(model, predictor, steps=steps)
    finally:
        predictor.close()


def _check_synthetic_parity(model, predictor, *, steps):
    if steps < 257:
        raise ValueError("parity requires at least 257 steps to cover warmup/chunking")
    rng = np.random.default_rng(104729)
    x = rng.normal(0.0, 1.0, (steps, INPUT_SIZE)).astype(np.float32)
    x[::257] *= np.float32(16.0)
    x[99:103] = 0.0
    was_training = model.training
    try:
        model.eval()
        device = model.head.weight.device
        boundaries = [0, 99, *range(256, steps, 256), steps]
        with torch.inference_mode():
            torch_x = torch.from_numpy(x[None]).to(device)
            reference, state = model.forward_chunk(torch_x)
            torch_parts, torch_carry = [], None
            for lo, hi in zip(boundaries[:-1], boundaries[1:]):
                part, torch_carry = model.forward_chunk(torch_x[:, lo:hi], torch_carry)
                torch_parts.append(part)
            torch_chunked = torch.cat(torch_parts, dim=1)[0].cpu().numpy()
            torch_chunked_state = torch_carry[:, 0].cpu().numpy()
        reference = reference[0].cpu().numpy()
        state = state[:, 0].cpu().numpy()
        start = time.perf_counter()
        actual, actual_state = predictor.forward_chunk(x)
        native_seconds = time.perf_counter() - start
        np.testing.assert_allclose(actual, reference, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        np.testing.assert_allclose(actual_state, state, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        np.testing.assert_allclose(actual, torch_chunked, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        np.testing.assert_allclose(actual_state, torch_chunked_state, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        pieces, carry = [], None
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            part, carry = predictor.forward_chunk(x[lo:hi], carry)
            pieces.append(part)
        np.testing.assert_array_equal(np.concatenate(pieces), actual)
        np.testing.assert_array_equal(carry, actual_state)
        # Separate calls reset; future input cannot change earlier outputs.
        np.testing.assert_array_equal(predictor(x[:257]), actual[:257])
        np.testing.assert_array_equal(predictor(x[:99]), actual[:99])
        return {
            "kind": "synthetic_only_native_parity", "steps": steps,
            "atol": PARITY_ATOL, "rtol": PARITY_RTOL,
            "output_max_abs_error": float(np.max(np.abs(actual - reference))),
            "state_max_abs_error": float(np.max(np.abs(actual_state - state))),
            "chunked_reference_max_abs_error": float(np.max(np.abs(actual - torch_chunked))),
            "chunked_state_max_abs_error": float(np.max(np.abs(actual_state - torch_chunked_state))),
            "full_chunk_warmup_reset_causal": "pass",
            "native_seconds": native_seconds,
            "estimated_128_sequence_seconds": native_seconds * 128 * 20000 / steps,
            "timing_scope": "one synthetic sequence, estimate excludes data/scaling/scoring I/O",
            "torch_version": str(torch.__version__), "numpy_version": np.__version__,
            "reference_device": str(device), "torch_num_threads": torch.get_num_threads(),
            "parameter_sha256": predictor.provenance["parameter_sha256"],
            "library_sha256": predictor.provenance["build"]["library_sha256"],
            "python_source_sha256": _sha256(Path(__file__)),
            "native_build": predictor.provenance["build"],
        }
    finally:
        model.train(was_training)


def check_residual_synthetic_parity(model, *, steps: int = 20000,
                                    library: Path | str = DEFAULT_LIBRARY) -> dict:
    """Verify one actual R32 checkpoint against CPU Torch, including chunk state.

    Training may leave the model on CUDA.  Native inference is CPU-only, so the
    numerical reference is an immutable CPU copy of the exact checkpoint.  The
    original model/device/training mode are never changed.
    """
    if steps < 257:
        raise ValueError("parity requires at least 257 steps to cover warmup/chunking")
    from .research_residual import ResidualGRU

    training_device = str(model.head.weight.device)
    reference_model = ResidualGRU(int(model.target_index), 17)
    reference_model.load_state_dict({
        name: value.detach().cpu() for name, value in model.state_dict().items()
    }, strict=True)
    reference_model.eval()
    predictor = NativeResidualGRUPredictor(reference_model, library=library)
    rng = np.random.default_rng(130363 + int(model.target_index))
    x = rng.normal(0.0, 1.0, (steps, RESIDUAL_INPUT_SIZE)).astype(np.float32)
    x[::257] *= np.float32(16.0)
    x[99:103] = 0.0
    try:
        device = reference_model.head.weight.device
        boundaries = [0, 99, *range(256, steps, 256), steps]
        with torch.inference_mode():
            torch_x = torch.from_numpy(x[None]).to(device)
            reference, state = reference_model.forward_chunk(torch_x)
            torch_parts, torch_carry = [], None
            for lo, hi in zip(boundaries[:-1], boundaries[1:]):
                part, torch_carry = reference_model.forward_chunk(
                    torch_x[:, lo:hi], torch_carry
                )
                torch_parts.append(part)
            torch_chunked = torch.cat(torch_parts, dim=1)[0].cpu().numpy()
            torch_chunked_state = torch_carry[:, 0].cpu().numpy()
        reference = reference[0].cpu().numpy()
        state = state[:, 0].cpu().numpy()
        start = time.perf_counter()
        actual, actual_state = predictor.forward_chunk(x)
        native_seconds = time.perf_counter() - start
        np.testing.assert_allclose(actual, reference, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        np.testing.assert_allclose(actual_state, state, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        np.testing.assert_allclose(actual, torch_chunked, atol=PARITY_ATOL, rtol=PARITY_RTOL)
        np.testing.assert_allclose(
            actual_state, torch_chunked_state, atol=PARITY_ATOL, rtol=PARITY_RTOL
        )
        pieces, carry = [], None
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            part, carry = predictor.forward_chunk(x[lo:hi], carry)
            pieces.append(part)
        np.testing.assert_array_equal(np.concatenate(pieces), actual)
        np.testing.assert_array_equal(carry, actual_state)
        np.testing.assert_array_equal(predictor(x[:257]), actual[:257])
        np.testing.assert_array_equal(predictor(x[:99]), actual[:99])
        return {
            "kind": "synthetic_only_native_residual_parity", "steps": steps,
            "target_index": int(model.target_index),
            "atol": PARITY_ATOL, "rtol": PARITY_RTOL,
            "output_max_abs_error": float(np.max(np.abs(actual - reference))),
            "state_max_abs_error": float(np.max(np.abs(actual_state - state))),
            "chunked_reference_max_abs_error": float(np.max(np.abs(actual - torch_chunked))),
            "chunked_state_max_abs_error": float(
                np.max(np.abs(actual_state - torch_chunked_state))
            ),
            "full_chunk_warmup_reset_causal": "pass",
            "native_seconds": native_seconds,
            "torch_version": str(torch.__version__), "numpy_version": np.__version__,
            "reference_device": str(device), "training_device": training_device,
            "torch_num_threads": torch.get_num_threads(),
            "parameter_sha256": predictor.provenance["parameter_sha256"],
            "library_sha256": predictor.provenance["build"]["library_sha256"],
            "python_source_sha256": _sha256(Path(__file__)),
            "native_build": predictor.provenance["build"],
        }
    finally:
        predictor.close()

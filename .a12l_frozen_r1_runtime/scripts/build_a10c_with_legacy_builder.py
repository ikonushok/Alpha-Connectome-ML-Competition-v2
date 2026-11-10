"""Build A10C by invoking the canonical builder from the original project."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from alpha_connectome.features import FEATURE_NAMES  # noqa: E402


LEGACY_ROOT = Path(r"C:\Users\Ilya\PycharmProjects\Alpha-Connectome-ML-Competition")
LEGACY_SRC = LEGACY_ROOT / "src"
LEGACY_PYTHON = LEGACY_ROOT / ".venv/Scripts/python.exe"
LEGACY_RUNTIME = LEGACY_SRC / "alpha_connectome/native_runtime.py"
SOURCE = ROOT / "artifacts/submissions/a10c_first_20261103"
REFERENCE = ROOT / "artifacts/submissions/a10c_first_v2_20261103/extracted"
DEFAULT_OUTPUT = ROOT / "artifacts/submissions/a10c_legacy_builder_v3_20261103"
DEFAULT_ARCHIVE = "submission_a10c_legacy_v3.zip"
COMPILER_IMAGE = "metro-audit-tools:20260930"
RUNTIME_IMAGE = "alpha-ct20-h96x2-validation:20261027"
SOURCE_LIBRARY_SHA256 = "0c7b880f049fe100b002161d67952547b87b5b5fc536c0c90d37b2b66190134c"
SOURCE_WEIGHTS_SHA256 = "d1b953bdb14b052e273b2aad3944c6fffce84b0857723e70d21b99c62692e0c8"


SOLUTION = '''import importlib.util
import json
from pathlib import Path
import sys
DIRECTORY = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_packaged_native_runtime", DIRECTORY / "native_runtime.py")
binding = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = binding
spec.loader.exec_module(binding)
FEATURE_NAMES = tuple(json.loads((DIRECTORY / "model/model.json").read_text(encoding="utf-8"))["features"])
class PredictionModel:
    def __init__(self):
        self._native = binding.NativeContext(1, model_directory=DIRECTORY)
    def predict(self, data_point):
        return self._native.predict(data_point)
    @property
    def seq_ix(self):
        info = self._native.info()
        return info[1] if info[2] else None
    @property
    def rows_in_sequence(self):
        return self._native.info()[3]
    @property
    def last_preclip(self):
        return self._native.last_raw()
    def close(self):
        self._native.close()
'''


ADAPTER_PREFIX = r'''
#define ac_create a10c_core_create
#define ac_destroy a10c_core_destroy
#define ac_reset a10c_core_reset
#define ac_predict a10c_core_predict
#define ac_route a10c_core_route
'''


ADAPTER_SUFFIX = r'''
#undef ac_create
#undef ac_destroy
#undef ac_reset
#undef ac_predict
#undef ac_route

#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <stdexcept>

struct AcConfig {
    int32_t abi, mode;
    const char *library, *model0, *model1;
    int32_t n_windows, windows[2], n_anchors, anchors[8], n_mean;
    double mean[8];
    int32_t n_std;
    double stddev[8];
    const char *anchor_names, *frozen_schema, *model_schema, *expected_schema;
    const char *pack, *targets;
    int32_t rounds, weighted, model_format;
};
struct AcArray {
    const void* data;
    int32_t kind, itemsize, native_endian, ndim;
    int64_t n0, n1, stride0, stride1;
};
struct AcPyBuffer {
    void* buf; void* obj; intptr_t len, itemsize; int readonly, ndim;
    char* format; intptr_t *shape, *strides, *suboffsets; void* internal;
};
struct AcPyBufferAPI {
    using Get = int(*)(void*, AcPyBuffer*, int);
    using Release = void(*)(AcPyBuffer*);
    Get get = nullptr; Release release = nullptr;
};
static AcPyBufferAPI legacy_buffers;
static thread_local std::string legacy_error;

class AcPyView {
public:
    AcPyBuffer value{};
    explicit AcPyView(void* object, bool writable=false) {
        if (!legacy_buffers.get) throw std::runtime_error("Python buffer API not registered");
        if (legacy_buffers.get(object, &value, 0x001c | (writable ? 1 : 0)) != 0)
            throw std::runtime_error("cannot obtain Python array buffer");
    }
    AcPyView(const AcPyView&) = delete;
    ~AcPyView() { if (value.obj) legacy_buffers.release(&value); }
    const char* format() const {
        const char* f = value.format ? value.format : "B";
        return (*f=='@'||*f=='='||*f=='<'||*f=='>'||*f=='!') ? f+1 : f;
    }
    intptr_t shape(int axis) const { return value.shape && axis < value.ndim ? value.shape[axis] : 0; }
    intptr_t stride(int axis) const { return value.strides && axis < value.ndim ? value.strides[axis] : value.itemsize; }
    const float* input() const {
        const char* f = format();
        if (!f || f[0] != 'f' || f[1] || value.itemsize != 4 || value.ndim != 1
                || shape(0) != 112 || stride(0) != 4 || !value.buf)
            throw std::runtime_error("contiguous float32 input (112,) required");
        return static_cast<const float*>(value.buf);
    }
    float* output() const {
        const char* f = format();
        if (!f || f[0] != 'f' || f[1] || value.itemsize != 4 || value.ndim != 1
                || shape(0) != 2 || stride(0) != 4 || value.readonly || !value.buf)
            throw std::runtime_error("writable contiguous float32 output (2,) required");
        return static_cast<float*>(value.buf);
    }
};

struct LegacyContext {
    void* core = nullptr;
    int64_t seq = 0;
    bool has_seq = false;
    int64_t rows = 0;
    bool last_requested = false;
    double last[2]{};
    std::mutex mutex;
    ~LegacyContext() { if (core) a10c_core_destroy(core); }
};

static std::string legacy_weights_path() {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void*>(&a10c_core_create), &info) || !info.dli_fname)
        throw std::runtime_error("cannot locate A10C adapter library");
    std::string path(info.dli_fname);
    auto slash = path.find_last_of('/');
    if (slash == std::string::npos) throw std::runtime_error("invalid A10C adapter path");
    return path.substr(0, slash + 1) + "weights.bin";
}
template<class F> static int legacy_guarded(F function) {
    try { legacy_error.clear(); return function(); }
    catch (const std::exception& error) { legacy_error = error.what(); return -1; }
    catch (...) { legacy_error = "unknown A10C adapter error"; return -1; }
}
static int legacy_consume(LegacyContext& context, const float* row, int64_t seq,
                          bool has_seq, bool need, float* output) {
    if (context.has_seq != has_seq || (has_seq && context.seq != seq)) {
        if (a10c_core_reset(context.core) != 0) throw std::runtime_error("A10C reset failed");
        context.seq = seq; context.has_seq = has_seq; context.rows = 0;
    }
    if (context.rows < 0 || context.rows >= 20000) throw std::runtime_error("A10C row count overflow");
    const int status = a10c_core_predict(context.core, row, static_cast<int>(context.rows), output);
    if (status != 0) throw std::runtime_error("A10C prediction failed");
    ++context.rows;
    context.last_requested = need;
    if (need) { context.last[0] = output[0]; context.last[1] = output[1]; return 1; }
    return 0;
}

API uint64_t ac_python_buffer_size() { return sizeof(AcPyBuffer); }
API int ac_python_buffer_api(void* get, void* release, uint64_t size) {
    if (!get || !release || size != sizeof(AcPyBuffer)) return -1;
    auto getter = reinterpret_cast<AcPyBufferAPI::Get>(get);
    auto releaser = reinterpret_cast<AcPyBufferAPI::Release>(release);
    if (legacy_buffers.get)
        return legacy_buffers.get == getter && legacy_buffers.release == releaser ? 0 : -1;
    legacy_buffers.get = getter; legacy_buffers.release = releaser; return 0;
}
API const char* ac_last_error() { return legacy_error.c_str(); }
API uint32_t ac_abi() { return 1; }
API uint64_t ac_config_size() { return sizeof(AcConfig); }
API uint64_t ac_array_size() { return sizeof(AcArray); }
API void* ac_create(const AcConfig* config) {
    try {
        legacy_error.clear();
        if (!config || config->abi != 1 || config->mode != 1)
            throw std::runtime_error("unsupported A10C adapter config");
        auto context = std::make_unique<LegacyContext>();
        const std::string weights = legacy_weights_path();
        context->core = a10c_core_create(weights.c_str());
        if (!context->core) throw std::runtime_error("cannot initialize A10C core");
        return context.release();
    } catch (const std::exception& error) { legacy_error = error.what(); return nullptr; }
    catch (...) { legacy_error = "A10C adapter construction failed"; return nullptr; }
}
API void ac_destroy(void* opaque) { delete static_cast<LegacyContext*>(opaque); }
API int ac_row(void* opaque, const AcArray* input, int64_t seq, int32_t has_seq,
               int32_t need, float* output) {
    return legacy_guarded([&] {
        if (!opaque || !input || !output || input->kind != 1 || input->itemsize != 4
                || !input->native_endian || input->ndim != 1 || input->n0 != 112
                || input->stride0 != 4 || !input->data)
            throw std::runtime_error("raw float32 row required");
        auto& context = *static_cast<LegacyContext*>(opaque);
        std::lock_guard<std::mutex> guard(context.mutex);
        return legacy_consume(context, static_cast<const float*>(input->data), seq,
                              has_seq != 0, need != 0, output);
    });
}
API int ac_row_buffer(void* opaque, void* input, void* output, int64_t seq,
                      int32_t has_seq, int32_t need) {
    return legacy_guarded([&] {
        if (!opaque) throw std::runtime_error("closed A10C predictor");
        AcPyView source(input), target(output, true);
        auto& context = *static_cast<LegacyContext*>(opaque);
        std::lock_guard<std::mutex> guard(context.mutex);
        return legacy_consume(context, source.input(), seq, has_seq != 0,
                              need != 0, target.output());
    });
}
API int ac_ensemble_row_buffer(void*, void*, void*, int64_t, int32_t, int32_t) { return -1; }
API int ac_features_row(void*, const AcArray*, int64_t, int32_t, void*) { return -1; }
API int ac_features_batch(void*, const AcArray*, int64_t, int32_t, void*, int64_t) { return -1; }
API int ac_predict_batch(void*, const AcArray*, int64_t, int32_t, const AcArray*, void*, void*, int64_t) { return -1; }
API int ac_preclip(void*, const AcArray*, void*) { return -1; }
API int ac_reset(void* opaque, int64_t seq, int32_t has_seq) {
    return legacy_guarded([&] {
        if (!opaque) throw std::runtime_error("closed A10C predictor");
        auto& context = *static_cast<LegacyContext*>(opaque);
        std::lock_guard<std::mutex> guard(context.mutex);
        if (a10c_core_reset(context.core) != 0) throw std::runtime_error("A10C reset failed");
        context.seq = seq; context.has_seq = has_seq != 0; context.rows = 0;
        context.last_requested = false; return 0;
    });
}
API int ac_reset_temporal(void* opaque, int64_t seq, int32_t has_seq) { return ac_reset(opaque, seq, has_seq); }
API int ac_info(void* opaque, int64_t* output) {
    return legacy_guarded([&] {
        if (!opaque || !output) throw std::runtime_error("closed A10C predictor");
        auto& context = *static_cast<LegacyContext*>(opaque);
        output[0] = 1; output[1] = context.seq; output[2] = context.has_seq;
        output[3] = context.rows; output[4] = 0; output[5] = 0; output[6] = 0;
        output[7] = context.last_requested; return 0;
    });
}
API int ac_names(void*, void*, int64_t) { return -1; }
API int ac_state(void*, int, void*, int64_t) { return -1; }
API int ac_last_raw(void* opaque, void* output) {
    return legacy_guarded([&] {
        if (!opaque || !output) throw std::runtime_error("missing A10C raw output");
        auto& context = *static_cast<LegacyContext*>(opaque);
        std::memcpy(output, context.last, sizeof(context.last)); return 0;
    });
}
API int ac_last_features(void*, void*) { return -1; }
API int ac_postprocess(int, void* raw, void* output) {
    return legacy_guarded([&] {
        if (!raw || !output) throw std::runtime_error("missing postprocess buffer");
        const auto* source = static_cast<const double*>(raw);
        auto* target = static_cast<float*>(output);
        for (int i = 0; i < 2; ++i)
            target[i] = static_cast<float>(std::max(-2.0, std::min(2.0, source[i])));
        return 0;
    });
}
'''


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(command: list[str], *, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {command}\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    return completed


def create_control(output: Path) -> Path:
    control = output / "control_source.npz"
    runner = r'''
import sys, types
from pathlib import Path
from types import SimpleNamespace as Point
import numpy as np
utils=types.ModuleType("utils");utils.DataPoint=Point;sys.modules["utils"]=utils
sys.path.insert(0,"/reference")
from solution import PredictionModel
rows=np.load("/source/input.npy",allow_pickle=False)[:256].copy()
need=np.arange(len(rows))>=99
model=PredictionModel();values=[]
try:
    for step,row in enumerate(rows):
        value=model.predict(Point(seq_ix=501,step_in_seq=step,need_prediction=bool(need[step]),state=row))
        if value is not None: values.append(value.copy())
finally:model.close()
np.savez_compressed("/output/control_source.npz",inputs=rows,need=need,expected=np.stack(values))
'''
    run([
        "docker", "run", "--rm", "--network", "none", "--cpus", "1",
        "--mount", f"type=bind,source={REFERENCE},target=/reference,readonly",
        "--mount", f"type=bind,source={SOURCE / 'synthetic_validation'},target=/source,readonly",
        "--mount", f"type=bind,source={output},target=/output",
        "--entrypoint", "python3", RUNTIME_IMAGE, "-c", runner,
    ])
    return control


def build(output: Path, archive_name: str) -> dict:
    output = output.resolve()
    submissions = (ROOT / "artifacts/submissions").resolve()
    if output.parent != submissions:
        raise ValueError("output must be a direct child of artifacts/submissions")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite evidence: {output}")
    for required in (LEGACY_PYTHON, LEGACY_RUNTIME, REFERENCE / "solution.py"):
        if not required.is_file():
            raise FileNotFoundError(required)
    source_core = SOURCE / "build/native_runtime.cpp"
    source_weights = SOURCE / "package/weights.bin"
    source_library = SOURCE / "package/native_runtime.so"
    if sha256(source_library) != SOURCE_LIBRARY_SHA256 or sha256(source_weights) != SOURCE_WEIGHTS_SHA256:
        raise ValueError("frozen A10C source artifacts changed")

    output.mkdir()
    package = output / "package"
    native = package / "native"
    model = package / "model"
    native.mkdir(parents=True)
    model.mkdir()
    (package / "solution.py").write_text(SOLUTION, encoding="utf-8", newline="\n")
    shutil.copyfile(LEGACY_RUNTIME, package / "native_runtime.py")
    shutil.copyfile(source_weights, native / "weights.bin")
    adapter_source = ADAPTER_PREFIX + source_core.read_text(encoding="utf-8") + ADAPTER_SUFFIX
    adapter_cpp = native / "a10c_adapter.cpp"
    adapter_cpp.write_text(adapter_source, encoding="utf-8", newline="\n")
    model_metadata = {
        "features": list(FEATURE_NAMES), "targets": ["t0", "t1"],
        "kind": "catboost", "format_version": 1,
    }
    write_json(model / "model.json", model_metadata)

    compile_command = [
        "docker", "run", "--rm", "--network", "none",
        "--mount", f"type=bind,source={native},target=/build",
        "--workdir", "/build", "--entrypoint", "g++", COMPILER_IMAGE,
        "-std=c++17", "-O3",
        "-DNDEBUG", "-mavx2", "-ffp-contract=off", "-fno-fast-math",
        "-fno-math-errno", "-fPIC", "-shared", "-fvisibility=hidden",
        "-static-libstdc++", "-static-libgcc", "a10c_adapter.cpp",
        "-o", "a10c_adapter.so", "-ldl", "-pthread",
    ]
    compiled = run(compile_command)
    (output / "compile.log").write_text(compiled.stdout + compiled.stderr, encoding="utf-8")
    library = native / "a10c_adapter.so"
    runtime = {
        "abi": 1,
        "model_backend": "cpp_catboost_v1",
        "library": "native/a10c_adapter.so",
        "sha256": sha256(library),
        "source": "native/a10c_adapter.cpp",
        "source_sha256": sha256(adapter_cpp),
        "source_dependencies": {},
        "catboost_evaluator": "native/a10c_adapter.so",
        "catboost_evaluator_sha256": sha256(library),
        "catboost_model_directory": "model",
        "a10c_source_library_sha256": SOURCE_LIBRARY_SHA256,
        "weights": "native/weights.bin",
        "weights_sha256": sha256(native / "weights.bin"),
    }
    write_json(package / "native_runtime.json", runtime)
    files = {
        path.relative_to(package).as_posix(): sha256(path)
        for path in sorted(package.rglob("*")) if path.is_file()
    }
    write_json(package / "BUILD.json", {
        "runtime": runtime,
        "files": files,
        "builder": str(LEGACY_ROOT),
        "scientific_recipe_changed": False,
        "training_or_fit_performed": False,
    })

    control = create_control(output)
    archive = output / archive_name
    runner = output / "run_legacy_builder.py"
    runner.write_text(
        "from pathlib import Path\n"
        "import json,sys\n"
        f"sys.path.insert(0, {str(LEGACY_SRC)!r})\n"
        "from alpha_connectome.submission_artifacts import finish_build\n"
        f"result=finish_build(Path({str(package)!r}),Path({str(archive)!r}),"
        f"[Path({str(control)!r})],runtime_image={RUNTIME_IMAGE!r},windows=False)\n"
        "print(json.dumps(result,indent=2))\n",
        encoding="utf-8",
    )
    completed = run([str(LEGACY_PYTHON), "-B", str(runner)], cwd=LEGACY_ROOT)
    (output / "legacy_builder_stdout.json").write_text(completed.stdout, encoding="utf-8")
    result = json.loads((output / "archive.json").read_text(encoding="utf-8"))
    manifest = {
        "schema": "a10c_legacy_builder_submission_v1",
        "status": "passed_canonical_legacy_builder",
        "archive": result,
        "legacy_builder_root": str(LEGACY_ROOT),
        "scientific_recipe_changed": False,
        "training_or_fit_performed": False,
        "external_submission": False,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--archive-name", default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.archive_name), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

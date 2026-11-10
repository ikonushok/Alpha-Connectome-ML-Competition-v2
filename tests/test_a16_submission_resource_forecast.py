import json
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
OLD_A16 = ROOT / "artifacts/submissions/a16_ens_legacy_v1_20261105"
A16 = ROOT / "artifacts/submissions/a16_ens_legacy_v2_20261105"
IMAGE = "alpha-ct20-h96x2-validation:20261027"
COMPILER_IMAGE = "metro-audit-tools:20260930"


def _local_acceptance_only() -> None:
    if os.environ.get("ALPHA_A16_LOCAL_ACCEPTANCE") != "1":
        pytest.skip("requires ignored local A16 submission evidence and Docker")


def test_a16_memory_evidence_measures_whole_cgroup_peak() -> None:
    """A platform-comparable claim must not substitute process RSS for cgroup peak."""
    _local_acceptance_only()
    evidence = json.loads(
        (A16 / "validation/a16_runtime_acceleration.json").read_text(encoding="utf-8")
    )

    assert evidence["process_peak_rss_bytes"] > 0
    assert {"memory.current", "memory.peak"} <= set(evidence["cgroup"])
    assert evidence["cgroup"]["memory.current"] > 0
    assert evidence["cgroup"]["memory.peak"] > 0


def test_a16_timeout_is_censored_and_forecast_does_not_invent_an_upper_bound() -> None:
    """A killed CHECK is censored evidence; no completion time or upper bound is known."""
    _local_acceptance_only()
    projection = json.loads((A16 / "timing_projection.json").read_text(encoding="utf-8"))
    forecast = projection["customer_projection"]
    readable = projection["human_readable_forecast"]

    assert readable["working_estimate"] == "50–55 minutes"
    assert readable["confidence"] == "low"
    assert readable["not_an_upper_bound"] is True

    assert forecast["full_run_performed"] is False
    assert forecast["platform_observation"] == {
        "completed": False,
        "termination": "SCORE:TIMEOUT",
        "displayed_elapsed_seconds": 61 * 60 + 57,
        "runtime_seconds": None,
        "semantics": "forced termination by organizers; completion time is unknown",
    }
    assert forecast["bound_kind"] == "censored_lower_bound_only"
    assert forecast["conservative_upper_seconds"] is None
    assert forecast["limit_seconds"] == 3600
    assert forecast["safety_margin_seconds"] > 0
    assert forecast["admission"] == "platform_retest_required"


def test_a16_optimized_package_manifest_binds_every_runtime_file() -> None:
    _local_acceptance_only()
    package = A16 / "package"
    build = json.loads((package / "BUILD.json").read_text(encoding="utf-8"))
    runtime = json.loads((package / "native_runtime.json").read_text(encoding="utf-8"))

    for relative, expected in build["files"].items():
        actual = hashlib.sha256((package / relative).read_bytes()).hexdigest()
        assert actual == expected, relative
    assert build["runtime"] == runtime
    assert runtime["model_backend"] == "cpp_a16_fused_avx2_block64_v2"
    assert runtime["source_dependencies"] == {}
    assert set(build["runtime_optimization"]["dynamic_dependencies"]) == {
        "libmvec.so.1", "libm.so.6"
    }
    assert hashlib.sha256((package / "native_runtime.py").read_bytes()).hexdigest() == (
        "6b1433ecc0748cba541380ce64ff843b6cb0baaaec080132010f9c2e6386d1cf"
    )


def test_a16_refrozen_control_changes_only_bounded_expected_predictions() -> None:
    _local_acceptance_only()
    with np.load(A16 / "control_source_a16.npz", allow_pickle=False) as old:
        old_values = {name: old[name].copy() for name in old.files}
    with np.load(A16 / "control_source_a16_v2.npz", allow_pickle=False) as new:
        new_values = {name: new[name].copy() for name in new.files}

    np.testing.assert_array_equal(new_values["inputs"], old_values["inputs"])
    np.testing.assert_array_equal(new_values["need"], old_values["need"])
    delta = np.abs(
        new_values["expected"].astype(np.float64)
        - old_values["expected"].astype(np.float64)
    )
    assert np.count_nonzero(
        new_values["expected"].view(np.uint32)
        != old_values["expected"].view(np.uint32)
    ) > 0
    assert float(delta.max()) <= 2e-6


def test_disposable_container_exposes_process_and_cgroup_memory_scopes(tmp_path: Path) -> None:
    """Measure both scopes in the same one-CPU container without changing A16 files."""
    _local_acceptance_only()
    package = (A16 / "package").resolve()
    control = (A16 / "control_source_a16.npz").resolve()
    if not package.is_dir() or not control.is_file():
        pytest.fail("local A16 package and control are required")

    runner = r'''
import json
import resource
import sys
import types
from types import SimpleNamespace as Point

import numpy as np


def read_int(name):
    path = "/sys/fs/cgroup/" + name
    try:
        value = open(path, "r", encoding="ascii").read().strip()
    except OSError:
        return None
    return None if value == "max" else int(value)


utils = types.ModuleType("utils")
utils.DataPoint = Point
sys.modules["utils"] = utils
sys.path.insert(0, "/package")
from solution import PredictionModel

saved = np.load("/control/control_source_a16.npz", allow_pickle=False)
inputs = saved["inputs"]
need = saved["need"]
model = PredictionModel()
try:
    for sequence in range(16):
        for step, row in enumerate(inputs):
            model.predict(Point(
                seq_ix=10_000 + sequence,
                step_in_seq=step,
                need_prediction=bool(need[step]),
                state=row,
            ))
finally:
    model.close()

process_peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
result = {
    "process_peak_rss_bytes": process_peak,
    "memory.current": read_int("memory.current"),
    "memory.peak": read_int("memory.peak"),
    "memory.max": read_int("memory.max"),
    "cpu.max": open("/sys/fs/cgroup/cpu.max", "r", encoding="ascii").read().strip(),
}
print(json.dumps(result, sort_keys=True))
'''
    command = [
        "docker", "run", "--rm", "--network", "none", "--cpus", "1",
        "--memory", "16g",
        "--mount", f"type=bind,source={package},target=/package,readonly",
        "--mount", f"type=bind,source={control.parent},target=/control,readonly",
        "--entrypoint", "python3", IMAGE, "-c", runner,
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    measured = json.loads(completed.stdout.strip().splitlines()[-1])
    print(json.dumps(measured, sort_keys=True))

    assert measured["cpu.max"] == "100000 100000"
    assert measured["memory.max"] == 16 * 1024**3
    assert measured["memory.current"] is not None
    assert measured["memory.peak"] is not None
    assert measured["memory.peak"] >= measured["memory.current"]
    assert measured["process_peak_rss_bytes"] > 0


def test_a16_avx2_block64_accelerates_full_sequence_and_bounds_drift() -> None:
    """Require useful speedup, not merely a prediction that the old build times out."""
    _local_acceptance_only()
    old_package = (OLD_A16 / "package").resolve()
    candidate_package = (A16 / "package").resolve()
    control = (A16 / "control_source_a16.npz").resolve()
    runner = r'''
import importlib, json, os, resource, statistics, sys, types, time
from types import SimpleNamespace as Point
import numpy as np

utils=types.ModuleType("utils");utils.DataPoint=Point;sys.modules["utils"]=utils
saved=np.load("/control/control_source_a16.npz",allow_pickle=False)
inputs=saved["inputs"]
outputs={};timings={}
for name,path in (("old","/old"),("candidate","/candidate")):
    sys.path.insert(0,path)
    for module_name in ("solution","native_runtime"):
        sys.modules.pop(module_name,None)
    solution=importlib.import_module("solution")
    measured=[]
    for repeat in range(8):
        model=solution.PredictionModel();values=[];started=time.perf_counter()
        try:
            for step in range(20000):
                value=model.predict(Point(seq_ix=10000+repeat,step_in_seq=step,
                    need_prediction=step>=99,state=inputs[step % len(inputs)]))
                if value is not None: values.append(value)
        finally:model.close()
        measured.append(time.perf_counter()-started)
        if repeat == 0: outputs[name]=np.asarray(values,dtype=np.float32)
    timings[name]=measured
    sys.path.pop(0)
absolute=np.abs(outputs["candidate"].astype(np.float64)-outputs["old"].astype(np.float64))
print(json.dumps({
    "old_seconds":timings["old"],"candidate_seconds":timings["candidate"],
    "old_median":statistics.median(timings["old"]),
    "candidate_median":statistics.median(timings["candidate"]),
    "speed_ratio":statistics.median(timings["candidate"])/statistics.median(timings["old"]),
    "max_abs":float(absolute.max()),"mean_abs":float(absolute.mean()),
    "different_float32_bits":int(np.count_nonzero(
        outputs["old"].view(np.uint32)!=outputs["candidate"].view(np.uint32))),
    "all_finite":bool(np.isfinite(outputs["candidate"]).all()),
    "process_peak_rss_bytes":int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024,
},sort_keys=True))
'''
    command = [
        "docker", "run", "--rm", "--network", "none", "--cpus", "1",
        "--memory", "16g",
        "--mount", f"type=bind,source={old_package},target=/old,readonly",
        "--mount", f"type=bind,source={candidate_package},target=/candidate,readonly",
        "--mount", f"type=bind,source={control.parent},target=/control,readonly",
        "--entrypoint", "python3", IMAGE, "-c", runner,
    ]
    completed = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=False, timeout=180,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    measured = json.loads(completed.stdout.strip().splitlines()[-1])
    print(json.dumps(measured, sort_keys=True))

    assert measured["all_finite"] is True
    assert measured["max_abs"] <= 2e-6
    assert measured["speed_ratio"] <= 0.85


def _instrument_a16_source(source: str) -> str:
    replacements = [
        (
            "#include <algorithm>\n",
            "#include <algorithm>\n#include <chrono>\n#include <cstdio>\n",
        ),
        (
            "    int next_step = 0;\n    int route = -1;\n};",
            "    int next_step = 0;\n    int route = -1;\n"
            "    std::uint64_t profile_ns[8]{};\n};",
        ),
        (
            "inline float clip(float value) { return std::min(2.0f, std::max(-2.0f, value)); }",
            "inline float clip(float value) { return std::min(2.0f, std::max(-2.0f, value)); }\n"
            "inline std::uint64_t profile_now() {\n"
            "    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(\n"
            "        std::chrono::steady_clock::now().time_since_epoch()).count());\n"
            "}",
        ),
        (
            "    if (ctx && ctx->forest) dlclose(ctx->forest);\n    delete ctx;\n}",
            "    if (ctx) {\n"
            "        std::fprintf(stderr, \"A16_PROFILE {\\\"preprocess\\\":%llu,\\\"a14_global_gru\\\":%llu,\"\n"
            "            \"\\\"a11_global_gru\\\":%llu,\\\"a14_specialist_gru\\\":%llu,\"\n"
            "            \"\\\"a14_lgb_pair\\\":%llu,\\\"a10c_t1\\\":%llu,\\\"a11_lgb_pair\\\":%llu,\"\n"
            "            \"\\\"total\\\":%llu}\\n\",\n"
            "            static_cast<unsigned long long>(ctx->profile_ns[0]),\n"
            "            static_cast<unsigned long long>(ctx->profile_ns[1]),\n"
            "            static_cast<unsigned long long>(ctx->profile_ns[2]),\n"
            "            static_cast<unsigned long long>(ctx->profile_ns[3]),\n"
            "            static_cast<unsigned long long>(ctx->profile_ns[4]),\n"
            "            static_cast<unsigned long long>(ctx->profile_ns[5]),\n"
            "            static_cast<unsigned long long>(ctx->profile_ns[6]),\n"
            "            static_cast<unsigned long long>(ctx->profile_ns[7]));\n"
            "    }\n"
            "    if (ctx && ctx->forest) dlclose(ctx->forest);\n    delete ctx;\n}",
        ),
        (
            "    alignas(32) float scaled[INPUT];\n",
            "    const auto profile_total_started = profile_now();\n"
            "    auto profile_started = profile_total_started;\n"
            "    alignas(32) float scaled[INPUT];\n",
        ),
        (
            "    for (int i = 0; i < X1_INPUT; ++i)\n"
            "        x1_scaled[i] = (x1[i] - ctx->x1_mean[i]) / ctx->x1_scale[i];\n"
            "    float global[2], specialist[2] = {0.0f, 0.0f}, a11_global[2];\n"
            "    model_step(ctx->models[0], scaled, ctx->states[0], global);\n"
            "    model_step(ctx->a11_global, x1_scaled, ctx->a11_state, a11_global);",
            "    for (int i = 0; i < X1_INPUT; ++i)\n"
            "        x1_scaled[i] = (x1[i] - ctx->x1_mean[i]) / ctx->x1_scale[i];\n"
            "    ctx->profile_ns[0] += profile_now() - profile_started;\n"
            "    float global[2], specialist[2] = {0.0f, 0.0f}, a11_global[2];\n"
            "    profile_started = profile_now();\n"
            "    model_step(ctx->models[0], scaled, ctx->states[0], global);\n"
            "    ctx->profile_ns[1] += profile_now() - profile_started;\n"
            "    profile_started = profile_now();\n"
            "    model_step(ctx->a11_global, x1_scaled, ctx->a11_state, a11_global);\n"
            "    ctx->profile_ns[2] += profile_now() - profile_started;",
        ),
        (
            "        for (int q = 0; q < 4; ++q)\n"
            "            model_step(ctx->models[q + 1], scaled, ctx->states[q + 1], specialist);",
            "        profile_started = profile_now();\n"
            "        for (int q = 0; q < 4; ++q)\n"
            "            model_step(ctx->models[q + 1], scaled, ctx->states[q + 1], specialist);\n"
            "        ctx->profile_ns[3] += profile_now() - profile_started;",
        ),
        (
            "        model_step(ctx->models[ctx->route + 1], scaled, ctx->states[ctx->route + 1], specialist);\n"
            "        if (!need) { ++ctx->next_step; return 0; }",
            "        profile_started = profile_now();\n"
            "        model_step(ctx->models[ctx->route + 1], scaled, ctx->states[ctx->route + 1], specialist);\n"
            "        ctx->profile_ns[3] += profile_now() - profile_started;\n"
            "        if (!need) { ctx->profile_ns[7] += profile_now() - profile_total_started; "
            "++ctx->next_step; return 0; }",
        ),
        (
            "        double lgb_correction[2]{};\n"
            "        if (ctx->forest_apply(ctx->forest0, ctx->forest1, features, lgb_correction) != 0) return -5;",
            "        double lgb_correction[2]{};\n"
            "        profile_started = profile_now();\n"
            "        const int a14_forest_status = ctx->forest_apply(\n"
            "            ctx->forest0, ctx->forest1, features, lgb_correction);\n"
            "        ctx->profile_ns[4] += profile_now() - profile_started;\n"
            "        if (a14_forest_status != 0) return -5;",
        ),
        (
            "        const float a10c1 = clip(features[117] + static_cast<float>(cb1::apply_raw(features)));",
            "        profile_started = profile_now();\n"
            "        const float a10c_raw = static_cast<float>(cb1::apply_raw(features));\n"
            "        ctx->profile_ns[5] += profile_now() - profile_started;\n"
            "        const float a10c1 = clip(features[117] + a10c_raw);",
        ),
        (
            "        double a11_tree[2]{};\n"
            "        if (ctx->forest_apply(ctx->a11_forest[ctx->route][0],\n"
            "                              ctx->a11_forest[ctx->route][1],\n"
            "                              x1_scaled, a11_tree) != 0) return -6;",
            "        double a11_tree[2]{};\n"
            "        profile_started = profile_now();\n"
            "        const int a11_forest_status = ctx->forest_apply(\n"
            "            ctx->a11_forest[ctx->route][0], ctx->a11_forest[ctx->route][1],\n"
            "            x1_scaled, a11_tree);\n"
            "        ctx->profile_ns[6] += profile_now() - profile_started;\n"
            "        if (a11_forest_status != 0) return -6;",
        ),
        (
            "    ++ctx->next_step;\n    return 0;\n}\n\n#undef ac_create",
            "    ctx->profile_ns[7] += profile_now() - profile_total_started;\n"
            "    ++ctx->next_step;\n    return 0;\n}\n\n#undef ac_create",
        ),
    ]
    result = source
    for old, new in replacements:
        if result.count(old) != 1:
            raise AssertionError(f"instrumentation anchor count is {result.count(old)}, expected 1")
        result = result.replace(old, new)
    return result


def test_a16_native_component_profile_identifies_acceleration_targets(tmp_path: Path) -> None:
    """Instrument a temporary copy and report where callback CPU time is spent."""
    _local_acceptance_only()
    source_package = (OLD_A16 / "package").resolve()
    profile_package = tmp_path / "package"
    shutil.copytree(source_package, profile_package)
    source_path = profile_package / "native/a16_adapter.cpp"
    source_path.write_text(
        _instrument_a16_source(source_path.read_text(encoding="utf-8")),
        encoding="utf-8",
        newline="\n",
    )

    native = (profile_package / "native").resolve()
    compile_command = [
        "docker", "run", "--rm", "--network", "none",
        "--mount", f"type=bind,source={native},target=/build",
        "--workdir", "/build", "--entrypoint", "g++", COMPILER_IMAGE,
        "-std=c++17", "-O3", "-DNDEBUG", "-mavx2", "-ffp-contract=off",
        "-fno-fast-math", "-fno-math-errno", "-fPIC", "-shared",
        "-fvisibility=hidden", "-static-libstdc++", "-static-libgcc",
        "a16_adapter.cpp", "-o", "a16_adapter.so", "-ldl", "-pthread",
    ]
    compiled = subprocess.run(
        compile_command, cwd=ROOT, capture_output=True, text=True, check=False, timeout=180,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr

    library = profile_package / "native/a16_adapter.so"
    library_sha = hashlib.sha256(library.read_bytes()).hexdigest()
    source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    runtime_path = profile_package / "native_runtime.json"
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    runtime["sha256"] = library_sha
    runtime["catboost_evaluator_sha256"] = library_sha
    runtime["source_sha256"] = source_sha
    runtime_path.write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")

    runner = r'''
import sys,types
from types import SimpleNamespace as Point
import numpy as np
utils=types.ModuleType("utils");utils.DataPoint=Point;sys.modules["utils"]=utils
sys.path.insert(0,"/package")
from solution import PredictionModel
saved=np.load("/control/control_source_a16.npz",allow_pickle=False)
inputs=saved["inputs"];need=saved["need"]
model=PredictionModel()
try:
    for sequence in range(8):
        for step in range(20000):
            row=inputs[step % len(inputs)]
            model.predict(Point(seq_ix=20000+sequence,step_in_seq=step,
                                need_prediction=step>=99,state=row))
finally:model.close()
'''
    run_command = [
        "docker", "run", "--rm", "--network", "none", "--cpus", "1",
        "--memory", "16g",
        "--mount", f"type=bind,source={profile_package.resolve()},target=/package,readonly",
        "--mount", f"type=bind,source={OLD_A16.resolve()},target=/control,readonly",
        "--entrypoint", "python3", IMAGE, "-c", runner,
    ]
    completed = subprocess.run(
        run_command, cwd=ROOT, capture_output=True, text=True, check=False, timeout=180,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    match = re.search(r"A16_PROFILE (\{.*\})", completed.stderr)
    assert match, completed.stdout + completed.stderr
    profile = json.loads(match.group(1))
    measured = {name: value for name, value in profile.items() if name != "total"}
    measured["unclassified"] = profile["total"] - sum(measured.values())
    shares = {name: value / profile["total"] for name, value in measured.items()}
    ranking = sorted(shares.items(), key=lambda item: item[1], reverse=True)
    print(json.dumps({"nanoseconds": profile, "shares": shares, "ranking": ranking}, indent=2))

    assert profile["total"] > 0
    assert all(value >= 0 for value in measured.values())
    assert sum(value for _, value in ranking[:3]) >= 0.5

"""Freeze/review-gated P4 real-development runtime; never trains or opens valid.

freeze reads metadata/weights only. run needs a separately authored matching
review. Each candidate benchmark and parity run gets a fresh CPU worker.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# This import performs the required LightGBM -> Torch -> PyArrow load order.
from alpha_connectome import research_runtime as rt
import numpy as np


def worker(protocol_path, review_path, variant, phase, run_id):
    protocol, output = rt.admit(protocol_path, review_path)
    review_sha = rt.file_hash(review_path)
    run = rt.read(output / "run/started.json")
    if (run["run_id"] != run_id or run["protocol_sha256"] != rt.file_hash(protocol_path)
            or run["review_sha256"] != review_sha):
        raise PermissionError("worker requires its matching admitted run receipt")
    destination = output / "run" / variant / phase
    destination.mkdir(parents=True, exist_ok=False)
    start, cpu = time.perf_counter(), time.process_time()
    pipeline, reader = None, None
    try:
        affinity = rt.pin_one_cpu()
        initial_memory = rt.memory_snapshot()
        for key in ("available_ram_bytes", "available_commit_bytes"):
            if key in initial_memory and initial_memory[key] < 4 * 1024 ** 3:
                raise MemoryError("runtime worker requires 4 GiB RAM/commit headroom")
        init = time.perf_counter()
        pipeline, model = rt.load_pipeline(protocol, variant)
        init_seconds = time.perf_counter() - init
        loaded_memory = rt.memory_snapshot()
        reader = rt.DevelopmentReader(protocol)
        records, read_seconds = [], 0.0

        def raw(seq):
            nonlocal read_seconds
            begun = time.perf_counter()
            result = reader.get(seq)
            read_seconds += time.perf_counter() - begun
            return result

        if phase == "benchmark":
            settings = rt.SPEC["benchmark"]
            first = raw(rt.SPEC["seq_ix"][0])
            samples, timing = rt.measured_prefix(pipeline, first, rt.SPEC["seq_ix"][0],
                settings["preflight_rows"], deadline=settings["preflight_wall_seconds"])
            np.save(destination / "preflight_ns.npy", samples, allow_pickle=False)
            rows = rt.benchmark_rows(samples.mean())
            preflight = {**rt.latency_summary(samples), **timing, "selected_measurement_rows": rows}
            all_samples = []
            del first
            for seq in rt.SPEC["seq_ix"]:
                values = raw(seq)
                for repeat in range(settings["repeats"]):
                    samples, timing = rt.measured_prefix(pipeline, values, seq, rows)
                    all_samples.append(samples)
                    records.append({"seq_ix": seq, "repeat": repeat, **timing,
                                    **rt.latency_summary(samples), "memory": rt.memory_snapshot()})
                del values
            combined = np.concatenate(all_samples)
            np.save(destination / "latency_ns.npy", combined, allow_pickle=False)
            result = {"preflight": preflight, "latency": rt.latency_summary(combined),
                      "records": records, "measurement_steps": [99, 99 + rows],
                      "parity_claim": False, "timing_scope": rt.SPEC["scope"]}
        else:
            # Every candidate must pass the bounded benchmark before any full
            # row parity calls are made; no blind 320k high-level Booster calls.
            benchmark = rt.read(output / "run" / variant / "benchmark/result.json")
            if benchmark["status"] != "completed" or benchmark["run_id"] != run_id:
                raise PermissionError("successful bounded benchmark required before parity")
            for number, seq in enumerate(rt.SPEC["seq_ix"]):
                values = raw(seq)
                other = raw(rt.SPEC["seq_ix"][(number + 1) % len(rt.SPEC["seq_ix"])])[:257].copy()
                record, arrays = rt.parity_sequence(pipeline, model, values, seq, rt.VARIANTS[variant][0], other)
                target = destination / f"seq_{seq}.npz"
                np.savez(target, **arrays)
                record["predictions_file"] = target.name
                record["predictions_sha256"] = rt.file_hash(target)
                rt.write_json(destination / f"seq_{seq}.json", record, exclusive=True)
                records.append(record)
                del values, other, arrays
            result = {"sequences": records, "full_row_chunk_complete": True, "rows": 80000}
        # Reauthenticate dependencies and review after every expensive action.
        rt.admit(protocol_path, review_path)
        if rt.file_hash(review_path) != review_sha:
            raise ValueError("review changed during worker execution")
        result.update(status="completed", variant=variant, phase=phase, run_id=run_id,
                      protocol_sha256=rt.file_hash(protocol_path), review_sha256=review_sha,
                      affinity=affinity, initial_memory=initial_memory, loaded_memory=loaded_memory,
                      final_memory=rt.memory_snapshot(), model_init_seconds=init_seconds,
                      read_seconds=read_seconds, wall_seconds=time.perf_counter() - start,
                      process_cpu_seconds=time.process_time() - cpu, created_utc=rt.utc_now())
        rt.write_json(destination / "result.json", result, exclusive=True)
        return {k: result[k] for k in ("status", "variant", "phase", "wall_seconds")}
    except BaseException as exc:
        rt.write_json(destination / "failure.json", {"type": type(exc).__name__, "error": str(exc),
            "details": getattr(exc, "details", None), "run_id": run_id,
            "wall_seconds": time.perf_counter() - start, "created_utc": rt.utc_now()}, exclusive=True)
        raise
    finally:
        if reader is not None:
            reader.close()
        if pipeline is not None:
            pipeline.close()


def run(protocol_path, review_path):
    protocol, output = rt.admit(protocol_path, review_path)
    run_root = output / "run"
    run_root.mkdir(exist_ok=False)
    run_id, start = uuid.uuid4().hex, time.perf_counter()
    review_sha = rt.file_hash(review_path)
    receipt = {"run_id": run_id, "protocol_sha256": rt.file_hash(protocol_path),
               "review_sha256": review_sha, "created_utc": rt.utc_now(), "variants": list(rt.VARIANTS)}
    rt.write_json(run_root / "started.json", receipt, exclusive=True)
    rt.write_json(run_root / "review.json", rt.read(review_path), exclusive=True)
    results = {}
    try:
        for variant in rt.VARIANTS:
            results[variant] = {}
            for phase in ("benchmark", "parity"):
                command = [sys.executable, "-B", str(Path(__file__).resolve()), "_worker",
                    "--protocol", str(Path(protocol_path).resolve()), "--review", str(Path(review_path).resolve()),
                    "--variant", variant, "--phase", phase, "--run-id", run_id]
                logfile = run_root / f"{variant}_{phase}.log"
                with logfile.open("x", encoding="utf-8") as stream:
                    child = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
                if child.returncode:
                    raise RuntimeError(f"{variant}/{phase} failed with exit {child.returncode}; see {logfile}")
                path = run_root / variant / phase / "result.json"
                result = rt.read(path)
                if (result["status"] != "completed" or result["run_id"] != run_id
                        or result["protocol_sha256"] != receipt["protocol_sha256"]
                        or result["review_sha256"] != review_sha):
                    raise ValueError("worker receipt mismatch")
                results[variant][phase] = {"path": path.relative_to(output).as_posix(), "sha256": rt.file_hash(path)}
                print(json.dumps({"completed": f"{variant}/{phase}", "wall_seconds": result["wall_seconds"]}), flush=True)
        rt.admit(protocol_path, review_path)
        if rt.file_hash(review_path) != review_sha:
            raise ValueError("review changed during run")
        result = {"status": "completed", **receipt, "results": results,
                  "wall_seconds": time.perf_counter() - start, "scope": rt.SPEC["scope"],
                  "scratch": "none; raw read one row group at a time, never persisted"}
        rt.write_json(run_root / "summary.json", result, exclusive=True)
        return result
    except BaseException as exc:
        rt.write_json(run_root / "failure.json", {"error": str(exc), "run_id": run_id,
            "results": results, "wall_seconds": time.perf_counter() - start, "utc": rt.utc_now()}, exclusive=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("spec", "inspect-native", "freeze", "run", "_worker"))
    parser.add_argument("--output", type=Path, default=rt.OUTPUT)
    parser.add_argument("--protocol", type=Path, default=rt.OUTPUT / "protocol.json")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--variant", choices=tuple(rt.VARIANTS))
    parser.add_argument("--phase", choices=("benchmark", "parity"))
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    if args.action == "spec":
        result = {"spec": rt.SPEC, "spec_sha256": rt.canonical_hash(rt.SPEC)}
    elif args.action == "inspect-native":
        result = rt.native_inventory()
    elif args.action == "freeze":
        result = rt.freeze(args.output)
    elif args.action == "run":
        if args.review is None:
            parser.error("run requires --review; freeze alone never permits raw access")
        result = run(args.protocol, args.review)
    else:
        if any(v is None for v in (args.review, args.variant, args.phase, args.run_id)):
            parser.error("worker requires review, variant, phase and run-id")
        result = worker(args.protocol, args.review, args.variant, args.phase, args.run_id)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

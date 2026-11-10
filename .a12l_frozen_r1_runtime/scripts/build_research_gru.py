"""Build the fixed W1-GRU AVX2 DLL with MSVC, using only Python stdlib.

All compiler intermediates stay in an owned TemporaryDirectory beside the DLL
and are removed on success/failure. The DLL and *.build.json are durable evidence.
There is no vcvars shell, package installation, downloaded code, or data access.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/alpha_connectome/native_gru.cpp"
DEFAULT_OUTPUT = ROOT / "artifacts/runs/research_20261101/W1-GRU/native/research_gru.dll"
FLAGS = ["/nologo", "/Bv", "/LD", "/O2", "/Ob2", "/std:c++17", "/EHsc", "/MD",
         "/arch:AVX2", "/fp:precise", "/DNDEBUG"]
LINK_FLAGS = ["/INCREMENTAL:NO"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _version(path: Path) -> tuple[int, ...]:
    return tuple(int(piece) for piece in path.name.split("."))


def find_toolchain() -> tuple[Path, Path]:
    base = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)"))
    candidates = list((base / "Microsoft Visual Studio").glob("*/BuildTools/VC/Tools/MSVC/*"))
    candidates = [p for p in candidates if (p / "bin/Hostx64/x64/cl.exe").is_file()]
    if not candidates:
        raise RuntimeError("MSVC x64 BuildTools compiler was not found")
    msvc = max(candidates, key=_version)
    kit = base / "Windows Kits/10"
    sdk_candidates = [p for p in (kit / "Lib").iterdir()
                      if (p / "um/x64/kernel32.lib").is_file()
                      and (kit / "Include" / p.name / "ucrt/stdio.h").is_file()]
    if not sdk_candidates:
        raise RuntimeError("Windows SDK x64 libraries/headers were not found")
    return msvc, max(sdk_candidates, key=_version)


def build(output: Path = DEFAULT_OUTPUT, *, force: bool = False) -> dict:
    if platform.system() != "Windows" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError("This explicit backend is Windows x64 MSVC AVX2; no fallback")
    output = output.resolve()
    if not output.is_relative_to(ROOT) or output.suffix.lower() != ".dll":
        raise ValueError("output must be a .dll inside this repository")
    binding = {
        "source_sha256": sha256(SOURCE), "builder_sha256": sha256(Path(__file__)),
        "compiler_flags": FLAGS, "linker_flags": LINK_FLAGS,
    }
    record = output.with_suffix(".build.json")
    if output.exists() and not force:
        if record.is_file():
            previous = json.loads(record.read_text(encoding="utf-8"))
            if (all(previous.get(k) == v for k, v in binding.items())
                    and previous.get("library_sha256") == sha256(output)):
                return previous
        raise FileExistsError("DLL exists without matching provenance; use --force to rebuild")
    msvc, sdk = find_toolchain()
    kit = sdk.parents[1]
    sdk_include = kit / "Include" / sdk.name
    compiler = msvc / "bin/Hostx64/x64/cl.exe"
    env = os.environ.copy()
    env["INCLUDE"] = os.pathsep.join(str(p) for p in (
        msvc / "include", sdk_include / "ucrt", sdk_include / "shared", sdk_include / "um"
    ))
    env["LIB"] = os.pathsep.join(str(p) for p in (
        msvc / "lib/x64", sdk / "ucrt/x64", sdk / "um/x64"
    ))
    env["PATH"] = str(compiler.parent) + os.pathsep + env.get("PATH", "")
    # Environment CL/_CL_/LINK options could silently change arithmetic/build.
    for name in ("CL", "_CL_", "LINK", "_LINK_"):
        env.pop(name, None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="compile-w1-gru-", dir=output.parent) as scratch:
        work = Path(scratch).resolve()
        if not work.is_relative_to(output.parent) or work == output.parent:
            raise RuntimeError("compiler scratch escaped its owned parent")
        library = work / "research_gru.dll"
        command = [str(compiler), *FLAGS, str(SOURCE), f"/Fo{work / 'native_gru.obj'}",
                   f"/Fe{library}", "/link", *LINK_FLAGS,
                   f"/IMPLIB:{work / 'native_gru.lib'}", f"/PDB:{work / 'native_gru.pdb'}"]
        result = subprocess.run(command, cwd=work, env=env, capture_output=True,
                                text=True, errors="replace", check=False)
        log = result.stdout + result.stderr
        if result.returncode or not library.is_file():
            raise RuntimeError(f"MSVC build failed ({result.returncode}):\n{log}")
        metadata = {
            "abi_version": 1, "backend": "MSVC x64 AVX2 float32",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            **binding, "source": str(SOURCE), "compiler": str(compiler),
            "compiler_sha256": sha256(compiler), "msvc_version": msvc.name,
            "windows_sdk_version": sdk.name, "python_version": platform.python_version(),
            "command": command, "compiler_output": log,
            "library_sha256": sha256(library), "library": str(output),
            "scratch_removed_on_exit": True,
        }
        shutil.copyfile(library, output)
        record.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    metadata = build(args.output, force=args.force)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

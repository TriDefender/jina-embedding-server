"""Build the optional Windows DLL explicitly with python -m native_cpu.build."""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


HERE = Path(__file__).resolve().parent
FLAGS = (
    "-std=c++17",
    "-O3",
    "-mavx512bf16",
    "-mavx512f",
    "-mavx512bw",
    "-mavx512vl",
    "-mavx512dq",
    "-mfma",
    "-mtune=znver5",
    "-mstackrealign",
    "-ffp-contract=off",
    "-fno-fast-math",
    "-shared",
    "-static",
)
SOURCES = ("attention.cpp", "projections.cpp", "norm.cpp", "pool.cpp")


def library_path():
    """Never silently reuse a DLL built with different kernel code or flags."""
    digest = hashlib.sha256(" ".join(FLAGS).encode())
    for name in (*SOURCES, "kernels.h"):
        # Git on Windows can switch between LF and CRLF across checkouts.
        digest.update((HERE / name).read_bytes().replace(b"\r\n", b"\n"))
    return HERE / "build" / f"jina-{digest.hexdigest()[:16]}.dll"


def build():
    if sys.platform != "win32":
        raise SystemExit("The optional Jina BF16 kernels require Windows x64.")
    runtime = Path(torch.__file__).parent / "lib" / "libiomp5md.dll"
    if not runtime.is_file():
        raise SystemExit(f"Missing PyTorch OpenMP runtime: {runtime}")
    target = library_path()
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / target.name
        subprocess.run(
            ["g++.exe", *FLAGS, *SOURCES, runtime, "-o", output],
            check=True,
            cwd=HERE,
        )
        output.replace(target)
    print(target)


if __name__ == "__main__":
    build()

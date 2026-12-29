"""Run bufferized MLIR with the LLVM execution engine on CPU tensors."""

import ctypes
import os
from pathlib import Path
import subprocess

from torch_mlir import ir
from torch_mlir.execution_engine import ExecutionEngine
from torch_mlir.runtime import get_ranked_memref_descriptor


def compile_mlir(source, *passes):
    opt = Path(os.environ["MLIR_OPT"])
    llvm = subprocess.check_output(
        [
            opt,
            *passes,
            "--promote-buffers-to-stack=max-alloc-size-in-bytes=4096",
            "--expand-strided-metadata",
            "--lower-affine",
            "--convert-scf-to-cf",
            "--llvm-request-c-wrappers",
            "--convert-to-llvm",
            "--reconcile-unrealized-casts",
        ],
        input=source,
        text=True,
        timeout=180,
    )
    runtime = opt.parents[1] / "lib/libmlir_c_runner_utils.so"
    with ir.Context():
        engine = ExecutionEngine(
            ir.Module.parse(llvm), opt_level=2, shared_libs=[str(runtime)]
        )

    def run(*tensors):
        # MLIR creates fresh descriptor classes. Using void pointers keeps
        # ctypes from caching two new pointer types per tensor on every call.
        descriptors = [get_ranked_memref_descriptor(t.numpy()) for t in tensors]
        addresses = [ctypes.c_void_p(ctypes.addressof(d)) for d in descriptors]
        engine.invoke("main", *map(ctypes.byref, addresses))

    return run

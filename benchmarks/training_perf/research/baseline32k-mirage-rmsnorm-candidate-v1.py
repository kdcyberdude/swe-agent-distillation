"""Default-off standalone Mirage-derived native-IR RMSNorm; no MPK installation."""
from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
import subprocess

SOURCE = Path(__file__).with_name("baseline32k-mirage-rmsnorm-primitive-v1.cu")


def compile_candidate(output: Path, *, arch, enabled=False):
    if not enabled:
        raise RuntimeError("Explicit root operation admission required")
    output = Path(output)
    if arch not in ("sm_89", "sm_120") or not output.is_absolute() or output.exists():
        raise ValueError("Fresh absolute root-owned SM89/SM120 binary required")
    command = ["/usr/local/cuda/bin/nvcc", "-O3", "-std=c++17", "--shared", "-Xcompiler=-fPIC",
               "--fmad=true", "-arch=" + arch, str(SOURCE), "-o", str(output)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    receipt = {"command": command, "returncode": result.returncode,
               "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
               "stdout": result.stdout[-4096:], "stderr": result.stderr[-8192:]}
    if result.returncode:
        raise RuntimeError(receipt)
    receipt["binary_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    return receipt


def bind(torch, binary: Path, *, enabled=False):
    if not enabled:
        raise RuntimeError("Explicit root operation admission required")
    library = ctypes.CDLL(str(Path(binary).resolve()))
    launch = library.launch_mirage_native_ir_norm
    launch.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    launch.restype = ctypes.c_int

    def operation(x, weight, output):
        if x.ndim != 2 or not 1 <= x.shape[0] <= 64 or x.shape[1] not in (256, 512, 1536, 5376):
            raise ValueError("Native vector widths256/512/1536/5376 and rows1..64 required")
        if weight.shape != (x.shape[1],) or output.shape != x.shape:
            raise ValueError("Matching learned weight and output required")
        operands = (x, weight, output)
        if any(a.dtype != torch.bfloat16 or a.device.type != "cuda" or a.device != x.device
               or not a.is_contiguous() or a.data_ptr() % 16 for a in operands):
            raise ValueError("Aligned resident same-device contiguous BF16 operands required")
        spans = sorted((a.data_ptr(), a.data_ptr() + a.numel() * a.element_size()) for a in operands)
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError("Disjoint resident operands required")
        code = launch(*(a.data_ptr() for a in operands), *x.shape,
                      torch.cuda.current_stream(x.device).cuda_stream)
        if code:
            raise RuntimeError("CUDA launch error " + str(code))
        return output
    return operation

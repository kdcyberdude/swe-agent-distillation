"""Bounded CPU-only compilation with explicit SM89 and no CUDA runtime queries."""
import hashlib
import json
import os
from pathlib import Path
import threading
import time


HERE = Path(__file__).resolve().parent
BUILD = HERE / "e2b-packed-kv-grad-cuda-resume-20261008-build-v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    os.environ.update(MAX_JOBS="2", TORCH_CUDA_ARCH_LIST="8.9", CUDA_HOME="/usr/local/cuda",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    if not {36, 37}.issubset(os.sched_getaffinity(0)):
        raise ValueError("The declared two compilation cores36/37 are unavailable")
    os.sched_setaffinity(0, {36, 37})
    import psutil
    import torch
    torch.set_num_threads(2)
    torch.cuda.is_available = lambda: False
    def forbidden(*args, **kwargs):
        raise RuntimeError("CUDA runtime/device call forbidden in CPU compilation")
    for name in ("init", "_lazy_init", "set_device", "get_device_properties", "device_count", "current_device"):
        setattr(torch.cuda, name, forbidden)
    from torch.utils.cpp_extension import load
    BUILD.mkdir(exist_ok=False)
    began = time.monotonic()
    stop = threading.Event()
    process = psutil.Process()
    peak, violations = [0], []
    def monitor():
        while not stop.wait(.05):
            children = process.children(recursive=True)
            try:
                rss = sum(p.memory_info().rss for p in [process, *children] if p.is_running())
                peak[0] = max(peak[0], rss)
                if rss > 6 * 2**30 or time.monotonic() - began > 175:
                    violations.append("6GiB RSS or175s inner compilation limit exceeded")
                    for child in reversed(children):
                        try: child.kill()
                        except psutil.NoSuchProcess: pass
                    return
            except psutil.NoSuchProcess:
                pass
    threading.Thread(target=monitor, daemon=True).start()
    source = HERE / "e2b_packed_kv_grad_cuda_resume_20261008.cu"
    report = {"schema": "e2b_packed_kv_cpu_compile_v1", "GPU_runtime_calls": 0,
              "cpu_affinity": [36, 37], "max_cpu_threads": 2, "RSS_limit_bytes": 6 * 2**30,
              "timeout_seconds": 180, "explicit_architecture": "8.9", "source_sha256": sha(source)}
    try:
        load(name="e2b_packed_kv_grad_cuda_resume_20261008_v1", sources=[str(source)],
             build_directory=str(BUILD), extra_cuda_cflags=["-O3", "-lineinfo"],
             extra_cflags=["-O2"], verbose=True)
        library = BUILD / "e2b_packed_kv_grad_cuda_resume_20261008_v1.so"
        if violations:
            raise RuntimeError(violations[0])
        report.update(status="CPU_ONLY_SM89_COMPILE_PASSED", library=str(library), library_sha256=sha(library))
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        stop.set()
        report.update(elapsed_seconds=time.monotonic() - began, peak_process_tree_RSS_bytes=peak[0],
                      resource_violations=violations)
        (BUILD / "compile-receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

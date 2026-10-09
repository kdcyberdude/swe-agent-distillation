"""Prepare by default; opt-in bounded CPU-only SM89 compilation after root admission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import threading
import time

HERE = Path(__file__).resolve().parent
BUILD = HERE / "e2b-compact-attention-cuda-resume-20261008-build-v1"
MODULE_NAME = "e2b_compact_attention_cuda_resume_20261008_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    for path, expected in plan['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Pinned compact component source changed: ' + path)
    if not args.run:
        print(json.dumps({'status': 'PREPARED_CPU_COMPILE_NOT_ADMITTED', 'GPU_calls': 0,
                          'compile_calls': 0, 'decision': plan['decision']}))
        return
    os.environ.update(MAX_JOBS="1", TORCH_CUDA_ARCH_LIST="8.9", CUDA_HOME="/usr/local/cuda",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    if not {36, 37}.issubset(os.sched_getaffinity(0)):
        raise ValueError('Declared compilation cores36/37 are unavailable')
    os.sched_setaffinity(0, {36, 37})
    import psutil
    import torch
    torch.set_num_threads(2)
    torch.cuda.is_available = lambda: False

    def no_gpu(name):
        def forbidden(*args, **kwargs):
            raise RuntimeError('CUDA runtime/device call forbidden in CPU compilation: ' + name)
        return forbidden

    for name in ('init', '_lazy_init', 'set_device', 'get_device_properties', 'device_count', 'current_device'):
        setattr(torch.cuda, name, no_gpu(name))
    from torch.utils.cpp_extension import load
    BUILD.mkdir(exist_ok=False)
    began, stop, process = time.monotonic(), threading.Event(), psutil.Process()
    peak, violations = [0], []

    def monitor():
        while not stop.wait(.05):
            try:
                children = process.children(recursive=True)
                rss = sum(child.memory_info().rss for child in [process, *children] if child.is_running())
                peak[0] = max(peak[0], rss)
                if rss > 6 * 2**30 or time.monotonic() - began > 175:
                    violations.append('6GiB RSS or175s compilation limit exceeded')
                    for child in reversed(children):
                        try: child.kill()
                        except psutil.NoSuchProcess: pass
                    return
            except psutil.NoSuchProcess:
                pass

    threading.Thread(target=monitor, daemon=True).start()
    report = {'schema': 'e2b_compact_attention_cpu_compile_v1', 'GPU_runtime_calls': 0,
              'cpu_affinity': [36, 37], 'max_cpu_threads': 2, 'max_ninja_jobs': 1,
              'RSS_limit_bytes': 6 * 2**30, 'timeout_seconds': 180,
              'explicit_architecture': '8.9', 'source_sha256': plan['source_sha256'],
              'torch': torch.__version__, 'cuda': torch.version.cuda}
    try:
        load(name=MODULE_NAME, sources=plan['translation_units'], build_directory=str(BUILD),
             extra_cuda_cflags=['-O3', '-lineinfo'], extra_cflags=['-O2'], verbose=True)
        if violations:
            raise RuntimeError(violations[0])
        library = BUILD / (MODULE_NAME + '.so')
        report.update(status='CPU_ONLY_SM89_COMPILE_PASSED', library=str(library), library_sha256=sha(library))
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        stop.set()
        report.update(elapsed_seconds=time.monotonic() - began, peak_process_tree_RSS_bytes=peak[0],
                      resource_violations=violations)
        (BUILD / 'compile-receipt.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

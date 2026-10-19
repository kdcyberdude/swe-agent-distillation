"""One bounded six-GPU CUDA/NVTX critical-path diagnostic, no PM counters."""
import argparse
import json
from pathlib import Path
import subprocess

import small_sft_compressed_mlp_scratch_nsys as parent


def command(root, extension, output):
    invocation = parent.command(root, extension, output)
    old = str(root/'benchmarks/training_perf/small_sft_compressed_mlp_scratch_profile.py')
    assert invocation.count(old) == 1
    invocation[invocation.index(old)] = str(root/'benchmarks/training_perf/small_sft62_profile_worker.py')
    return invocation


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--extension', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    from gpu_queue import UUIDS
    import sys
    sys.path.insert(0, str(Path(__file__).parent/'research'))
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB, list(UUIDS)).values())
    invocation = command(root, a.extension, a.output)
    (a.output/'invocation.json').write_text(json.dumps(invocation, indent=2)+'\n')
    child = subprocess.run(invocation, timeout=220, pass_fds=descriptors)
    size = sum(p.stat().st_size for p in a.output.rglob('*') if p.is_file())
    if child.returncode or size > 2**30:
        raise RuntimeError('Bounded Nsight diagnostic failed')
    from small_sft62_sustained import model_binary_paths
    if model_binary_paths(a.output):
        raise ValueError('Model binary export policy violated')
    if not all((a.output/name).is_file() for name in ('trace.nsys-rep', 'trace.sqlite')):
        raise ValueError('Retained raw timeline and SQLite required')
    (a.output/'diagnostic.json').write_text(json.dumps(dict(passed=True, output_bytes=size,
        model_binary_exports=0, scope='CUDA/NVTX timing diagnostic only; no useful MFU/quality/hardware-counter claim.'), indent=2)+'\n')

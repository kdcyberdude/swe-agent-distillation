"""Bounded integrity closure and vendor Nsight reports on an analysis copy."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    artifacts = root/'benchmarks/results/training_perf/small_sft70_20261016'
    runpy.run_path(str(artifacts/'async_peer_forward_nsys_integrity_close_v1.py'), run_name='__main__')
    original = args.profile/'trace.sqlite'
    before = sha(original)
    copy = args.output/'trace.sqlite'
    shutil.copyfile(original, copy)
    command = ['/usr/local/cuda-13/bin/nsys', 'stats', '--report',
               'nvtx_gpu_proj_trace,cuda_kern_exec_trace:nvtx-name,cuda_gpu_trace:nvtx-name,nvtx_kern_sum',
               '--format', 'csv', '--output', str(args.output/'report'), str(copy)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    (args.output/'stdout').write_text(result.stdout)
    (args.output/'stderr').write_text(result.stderr)
    assert sha(original) == before
    if result.returncode:
        raise RuntimeError(result.stdout[-3000:]+result.stderr[-3000:])
    reports = sorted(args.output.glob('report*.csv'))
    assert len(reports) == 4 and all(p.stat().st_size for p in reports)
    (args.output/'result.json').write_text(json.dumps(dict(
        passed=True, command=command, original_sqlite_sha256=before,
        reports={str(p): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in reports},
        scope='Vendor launch-correlation/NVTX projection reports only. Queue delay is not idle time or proof of dependency readiness. Analysis uses a copy; raw profile bytes retained.'), indent=2)+'\n')
    print(json.dumps(dict(passed=True, reports=[p.name for p in reports])))

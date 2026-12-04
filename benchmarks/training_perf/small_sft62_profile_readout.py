"""Retain vendor-correlated local timeline costs from one completed diagnostic."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    if not json.loads((a.profile/'diagnostic.json').read_text())['passed']:
        raise ValueError('Completed bounded diagnostic required')
    states = [json.loads((a.profile/f'rank{rank}.training-state.json').read_text()) for rank in range(6)]
    if len(states[0]['tensors']) != 400 or any(s['tensors'] != states[0]['tensors'] for s in states[1:]):
        raise ValueError('All400 finite actual state replicas required')
    original = a.profile/'trace.sqlite'
    before = sha(original)
    copy = a.output/'trace.sqlite'
    shutil.copyfile(original, copy)
    command = ['/usr/local/cuda-13/bin/nsys', 'stats', '--report',
        'nvtx_gpu_proj_trace,cuda_kern_exec_trace:nvtx-name,cuda_gpu_trace:nvtx-name,nvtx_kern_sum',
        '--format', 'csv', '--output', str(a.output/'report'), str(copy)]
    with (a.output/'vendor.stdout').open('x') as out, (a.output/'vendor.stderr').open('x') as err:
        subprocess.run(command, stdout=out, stderr=err, timeout=90, check=True)
    if sha(original) != before:
        raise ValueError('Original raw profile changed')
    reports = sorted(a.output.glob('report*.csv'))
    if len(reports) != 4 or not all(p.stat().st_size for p in reports):
        raise ValueError('All four unchanged vendor correlation reports required')
    for script, arguments in (
        ('small_sft_async_peer_forward_nsys_summary.py',
         ['--stats', str(a.output), '--output', str(a.output/'summary.json')]),
        ('small_sft_unscoped_kernel_cost.py',
         ['--summary', str(a.output/'summary.json'), '--trace',
          str(a.output/'report_cuda_gpu_trace_nvtx-name.csv'), '--output', str(a.output/'geometry.json')])):
        with (a.output/(script+'.log')).open('x') as log:
            subprocess.run([sys.executable, str(HERE/script), *arguments],
                stdout=log, stderr=subprocess.STDOUT, timeout=45, check=True)
    (a.output/'result.json').write_text(json.dumps(dict(passed=True,
        finite_replica_state_tensors=400, original_sqlite_sha256=before,
        reports_sha256={str(p):sha(p) for p in reports},
        scope='Current compressed scratch recipe diagnostic. Unchanged vendor correlation, repeated cycle identities, all activity counts/sums/unions checked. Local costs do not establish causal savings or sustained MFU.'), indent=2)+'\n')

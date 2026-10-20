"""Bounded all-six unchanged diagnostic; retain inputs, never model binaries."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from small_sft62_attention_run import validate_extension

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--extension', type=Path, required=True)
    p.add_argument('--CPU-job', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    read = lambda path: json.loads(path.read_text())
    validate_extension(a.extension)
    if read(a.CPU_job/'receipt.json').get('exit_code') != 0 or not read(a.CPU_job/'worker/result.json')['passed']:
        raise ValueError('Actual CPU capture/adapter proof required')
    for name, digest in read(a.CPU_job/'job.json')['source_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError('CPU source pin changed: '+name)
    sys.path.insert(0, str(HERE/'research'))
    from gpu_queue import UUIDS
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB, list(UUIDS)).values())
    model = a.output/'native'
    command = [str(ROOT/'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
        str(HERE/'small_sft62_global_capture_worker.py'), '--output', str(model),
        '--compressible-extension', str(a.extension), '--candidate', 'optimized',
        '--attention-cache', '--resident-cache', '--repeats', '1']
    with (a.output/'native.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=245,
                       check=True, pass_fds=descriptors)
    result = read(model/'result.json')
    if not result['diagnostic_timing'] or result['measured_loop']['updates'] != 1:
        raise ValueError('One original diagnostic update required')
    meta = read(model/'capture-global34/metadata.json')
    fixture = model/'capture-global34/operands.safetensors'
    if (meta['query']['shape'] != [1, 8, 32140, 512] or meta['incoming']['shape'] != [1, 32140, 8, 512]
            or hashlib.sha256(fixture.read_bytes()).hexdigest() != meta['sha256']):
        raise ValueError('Actual natural32K global34 fixture identity required')
    states = [read(model/f'rank{rank}.training-state.json') for rank in range(6)]
    if len(states[0]['tensors']) != 400 or any(s['tensors'] != states[0]['tensors'] for s in states[1:]):
        raise ValueError('Original400 finite state replicas required')
    for rank in range(6):
        rms = read(model/f'rank{rank}.residual-rms.json')
        resource = read(model/f'rank{rank}.compressed-attention.json')
        if not rms['enabled'] or not rms['restored'] or not resource['passed']:
            raise ValueError('Current all-six RMS and memory contract required')
    if list(model.rglob('*.training-state.safetensors')) or list(model.rglob('adapters.full.safetensors')):
        raise ValueError('Model binary export policy violated')
    size = sum(path.stat().st_size for path in a.output.rglob('*') if path.is_file())
    if size > 3*2**30:
        raise ValueError('ThreeGiB numerical evidence bound exceeded')
    (a.output/'result.json').write_text(json.dumps(dict(passed=True, output_bytes=size,
        fixture_sha256=meta['sha256'], model_binary_disk_exports=0,
        scope='One unchanged current six-device warm/reset update; actual global34 Q/K/V/upstream numerical fixture. No new primal arithmetic, performance or MFU claim.'), indent=2)+'\n')
